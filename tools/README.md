# ops-tools

Tools for developing charms with [Ops](https://github.com/canonical/operator).

`ops-tools` generates the `config` and `actions` sections of a charm's `charmcraft.yaml` from the Python classes that the charm loads its config and action parameters into. The Python code is then the single source of truth, and CI can check that the YAML is up to date.

For example, in a charm directory whose `src/charm.py` has a `Config` class and action classes named like `RunBackupAction`:

```sh
uvx ops-tools generate-config
uvx ops-tools generate-actions
```

These replace the `config` and `actions` sections of `charmcraft.yaml`, and leave the rest of the file as it is. To check that the YAML is up to date, add `--check`.

If the classes are Pydantic models, install the `pydantic` extra:

```sh
uvx --from 'ops-tools[pydantic]' ops-tools generate-config
```

For more information, see [How to generate config and actions YAML from Python classes](https://canonical.com/juju/docs/ops/latest/howto/generate-config-and-actions-from-python-classes/).
