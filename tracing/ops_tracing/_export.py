# Copyright 2025 Canonical Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this
# file except in compliance with the License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under
# the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific language
# governing permissions and limitations under the License.

"""OTLP exporter for the ops-tracing extension."""

from __future__ import annotations

import contextlib
import http.client
import logging
import pathlib
import socket
import ssl
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Sequence

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from . import _otlp_json
from ._buffer import Buffer

EXPORT_TIMEOUT: int | float = 1  # seconds
"""How long each socket operation of a request to the backend may take."""

REQUEST_TIMEOUT: int | float = 2  # seconds
"""How long a whole request to the backend may take, however the server trickles data."""

SENDOUT_FACTOR: int = 10
"""How many buffered chunks to send out for each incoming chunk."""

logger = logging.getLogger(__name__)

# We should really be using TLSv1_3.
# However at least this deployment option doesn't support 1.3 yet
# https://github.com/canonical/tempo-coordinator-k8s-operator/issues/146
#
# Integration provider                   Requirer                           Interface
# s3-integrator:s3-credentials           tempo:s3                           s3
# s3-integrator:s3-integrator-peers      s3-integrator:s3-integrator-peers  s3-integrator-peers
# self-signed-certificates:certificates  tempo:certificates                 tls-certificates
# self-signed-certificates:send-ca-cert  tracing-tester:receive-ca-cert     certificate_transfer
# tempo:peers                            tempo:peers                        tempo_peers
# tempo:tempo-cluster                    tempo-worker:tempo-cluster         tempo_cluster
# tempo:tracing                          tracing-tester:charm-tracing       tracing


class BufferingSpanExporter(SpanExporter):
    """Buffers and sends out trace data."""

    cache: dict[str | None, ssl.SSLContext]

    def __init__(self, buffer_path: pathlib.Path):
        self.buffer = Buffer(buffer_path)
        self.lock = threading.Lock()
        self.cache = {}

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Export a batch of telemetry data.

        Note that this function cannot be instrumented to avoid data loops or recursion.
        """
        try:
            # Notes:
            # This function is called in a helper thread, which is daemonic.
            # When the dispatch is done, telemetry is shut down, causing the main thread to wait.
            # We don't want the main thread to wait for longer than 10s.
            # Margins:
            # - 1s safety margin
            # - 1s for buffered data time overhang
            # - 2s for live data
            # We don't distinguish between an export in background or due to shutdown.
            # We'll limit the running time of each export to (10 - 4) seconds.
            deadline = time.monotonic() + 6

            assert spans  # ruff: ignore[assert]  # The BatchSpanProcessor won't call us if there's no data.
            rv = self.buffer.pushpop((_otlp_json.encode_spans(spans), _otlp_json.CONTENT_TYPE))
            assert rv  # ruff: ignore[assert]  # We've just pushed something in.
            self.do_export(*rv)

            for _ in range(SENDOUT_FACTOR - 1):
                if time.monotonic() > deadline:
                    break
                if not (rv := self.buffer.pushpop()):
                    break
                self.do_export(*rv)

            return SpanExportResult.SUCCESS
        except Exception:
            logger.exception('Exporting trace data')
            raise

    def ssl_context(self, ca: str | None) -> ssl.SSLContext:
        """Create an SSL context with our CA list and settings."""
        if context := self.cache.get(ca):
            return context
        context = self._ssl_context(ca)
        self.cache.clear()
        self.cache[ca] = context
        return context

    def _ssl_context(self, ca: str | None) -> ssl.SSLContext:
        context = ssl.create_default_context(cadata=ca)
        context.minimum_version = ssl.TLSVersion.TLSv1_2  # See comment at the top of module
        context.set_alpn_protocols(['http/1.1'])
        # The partial chain flag allows trusting intermediate CAs in the CA list
        # without the matching root CA.
        # Enabled by default in Python 3.13+, needed explicitly before that.
        context.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
        # Can't use strict certificate chain validation until our self-signed ca is fixed
        # https://github.com/canonical/self-signed-certificates-operator/issues/330
        # https://github.com/canonical/tls-certificates-interface/pull/333
        # Enabled by default in Python 3.13+, so must be explicitly cleared.
        context.verify_flags &= ~ssl.VERIFY_X509_STRICT
        return context

    def do_export(self, buffered_id: int, data: bytes, mime: str) -> None:
        """Export buffered data and remove it from the buffer on success."""
        config = self.buffer.load_destination()
        if not config.url:
            return

        if not config.url.startswith(('http://', 'https://')):
            raise ValueError(f'{config.url=} must be an HTTP or HTTPS URL')
        context = self.ssl_context(config.ca) if config.url.startswith('https://') else None

        request = urllib.request.Request(  # ruff: ignore[suspicious-url-open-usage]
            config.url,
            data=data,
            headers={'Content-Type': mime},
            method='POST',
        )
        try:
            with _open(request, context):
                pass
        except urllib.error.HTTPError as e:
            with e.fp:
                resp = e.fp.read(1000)
            logger.error(f'Tracing collector at {config.url} rejected our data, {e.code=} {resp=}')
        except OSError:
            # URLError, TimeoutError, SSLError, socket.error
            # We silence these errors, as a misconfigured system would produce too many.
            pass
        except Exception:
            logger.exception('Failed to send trace data out')
        else:
            self.buffer.remove(buffered_id)

    def shutdown(self) -> None:
        """Shut down the exporter."""
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """No-op, as the real exporter doesn't buffer."""
        return True


def _open(
    request: urllib.request.Request, context: ssl.SSLContext | None
) -> http.client.HTTPResponse:
    """Send the request, giving up once the whole request has taken REQUEST_TIMEOUT.

    ``EXPORT_TIMEOUT`` only bounds each socket operation, so a server that sends a
    byte every so often could otherwise hold the request open indefinitely, and the
    dispatch would wait for the batch processor to give up on the export thread.
    When the time is up, the request's sockets are shut down and this raises an
    ``OSError`` (``TimeoutError`` if the request otherwise ended cleanly), which
    keeps the data buffered for a later export.
    """
    with _Deadline(REQUEST_TIMEOUT) as deadline:
        opener = urllib.request.build_opener(
            _DeadlineHTTPHandler(deadline),
            _DeadlineHTTPSHandler(deadline, context),
        )
        response = opener.open(request, timeout=EXPORT_TIMEOUT)
        # Shutting down the socket can end a response early but cleanly (for example,
        # the end of the stream also ends the headers), so check that the response
        # wasn't cut short.
        if deadline.expired:
            response.close()
            raise TimeoutError(f'Request took longer than {REQUEST_TIMEOUT}s')
        return response


class _Deadline:
    """Shut down the sockets of a request if it outlasts its time limit."""

    def __init__(self, seconds: float):
        self._lock = threading.Lock()
        self._sockets: list[socket.socket] = []
        self._expired = False
        self._done = False
        self._timer = threading.Timer(seconds, self._expire)
        self._timer.daemon = True

    def __enter__(self) -> _Deadline:
        self._timer.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._timer.cancel()
        with self._lock:
            self._done = True
            sockets, self._sockets = self._sockets, []
        for sock in sockets:
            sock.close()

    @property
    def expired(self) -> bool:
        """Whether the time limit has passed."""
        with self._lock:
            return self._expired

    def watch(self, conn: http.client.HTTPConnection) -> None:
        """Track the sockets that the connection creates."""
        # HTTPConnection.connect() (which HTTPSConnection.connect() calls before
        # wrapping the socket in TLS) creates its socket through this attribute.
        create_connection = conn._create_connection  # type: ignore

        def _create_connection(*args: Any, **kwargs: Any) -> socket.socket:
            sock = create_connection(*args, **kwargs)
            self._add(sock)
            return sock

        conn._create_connection = _create_connection  # type: ignore

    def _add(self, sock: socket.socket) -> None:
        # Keep a duplicate: wrapping the socket in TLS detaches the original, and
        # shutdown() acts on the underlying socket, whichever descriptor is used.
        # This also avoids calling SSLSocket.shutdown() from another thread.
        dup = sock.dup()
        with self._lock:
            if not (self._expired or self._done):
                self._sockets.append(dup)
                return
            expired = self._expired
        if expired:
            _shutdown(dup)
        dup.close()

    def _expire(self) -> None:
        with self._lock:
            if self._done:
                return
            self._expired = True
            for sock in self._sockets:
                _shutdown(sock)


def _shutdown(sock: socket.socket) -> None:
    # An OSError here means the socket is already disconnected.
    with contextlib.suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)


class _DeadlineHTTPHandler(urllib.request.HTTPHandler):
    def __init__(self, deadline: _Deadline):
        super().__init__()
        self._deadline = deadline

    def do_open(self, http_class: type[http.client.HTTPConnection], req, **http_conn_args):  # type: ignore
        return super().do_open(_watched(http_class, self._deadline), req, **http_conn_args)


class _DeadlineHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, deadline: _Deadline, context: ssl.SSLContext | None):
        super().__init__(context=context)
        self._deadline = deadline

    def do_open(self, http_class: type[http.client.HTTPConnection], req, **http_conn_args):  # type: ignore
        return super().do_open(_watched(http_class, self._deadline), req, **http_conn_args)


def _watched(http_class: type[http.client.HTTPConnection], deadline: _Deadline):
    def factory(*args: Any, **kwargs: Any) -> http.client.HTTPConnection:
        conn = http_class(*args, **kwargs)  # type: ignore
        deadline.watch(conn)
        return conn

    return factory
