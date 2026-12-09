(generate-config-and-actions-from-python-classes)=
# How to generate config and actions YAML from Python classes

If your charm loads its config into a class with [](ops.CharmBase.load_config) and its action parameters into classes with [](ops.ActionEvent.load_params), you can generate the `config` and `actions` sections of `charmcraft.yaml` from those classes. The classes are then the only place where you define the config options and action parameters.

The `ops-tools` command generates the YAML. It's a separate package from Ops, because you only need it while developing the charm.

See first:

- {ref}`manage-configuration`
- {ref}`manage-actions`

## Write the classes

`ops-tools` generates a config option or an action parameter for each attribute of a class. Underscores in attribute names become hyphens. The class can be a dataclass, a Pydantic model, or any other class that `load_config()` and `load_params()` support.

Give each attribute a description. The simplest way is an attribute docstring:

```python
@dataclasses.dataclass(frozen=True, kw_only=True)
class Config:
    log_level: str = 'info'
    """The level to log at."""
    api_token: ops.Secret | None = None
    """A secret holding the workload's API token."""
```

`ops-tools` reads attribute docstrings from the source code of the class. For new code, we recommend an explicit description, which doesn't depend on the source code. For a dataclass, put the description in the field's metadata:

```python
@dataclasses.dataclass(frozen=True, kw_only=True)
class Config:
    log_level: str = dataclasses.field(
        default='info', metadata={'description': 'The level to log at.'}
    )
```

For a Pydantic model, use `pydantic.Field(description=...)`. If an attribute has both an explicit description and a docstring, `ops-tools` uses the explicit description.

For an action, name the class after the action, with an `Action` suffix. For example, the `RunBackupAction` class generates the `run-backup` action. The class docstring is the action's description:

```python
class Compression(enum.Enum):
    GZ = 'gzip'
    BZ = 'bzip2'


@dataclasses.dataclass(frozen=True, kw_only=True)
class RunBackupAction:
    """Back up the database."""

    filename: str
    """The name of the backup file."""
    compression: Compression = Compression.GZ
    """The type of compression to use."""
```

An action parameter without a default is a required parameter.

The YAML types come from the type annotations:

| Python type | Config option type | Action parameter type |
|---|---|---|
| `str` | `string` | `string` |
| `int` | `int` | `integer` |
| `float` | `float` | `number` |
| `bool` | `boolean` | `boolean` |
| `ops.Secret` | `secret` | `string` |
| A subclass of `enum.Enum` | `string` | `string`, with an `enum` list of the values |
| `list[X]` or `tuple[X, ...]` | `string` | `array`, with `items` of the type of `X` |

An optional type, such as `int | None`, has the same YAML type as the type without `None`. Any other type, such as `int | str`, is a string.

## Generate the YAML

In the charm's root directory, run:

```text
uvx ops-tools generate-config
uvx ops-tools generate-actions
```

`generate-config` uses the class called `Config` in `src/charm.py`. `generate-actions` uses all the classes in `src/charm.py` with a name that ends in `Action`.

The classes in `src/charm.py` include the classes that it imports, such as an action class from a charm library. If one of the classes is a base class of another, `generate-actions` skips the base class. This means that you can import a base class from a library and subclass it, without getting an action for the base class.

The commands replace the `config` and `actions` sections of `charmcraft.yaml`, and leave the rest of the file as it is. Comments and the order of the other keys are kept. Comments inside the `config` and `actions` sections are replaced along with the rest of the section. If `charmcraft.yaml` doesn't have the section, `ops-tools` adds it at the end of the file.

`ops-tools` imports `src/charm.py` to find the classes. Make sure that `src/charm.py` only calls `ops.main()` inside an `if __name__ == '__main__':` block, as in the charm that `charmcraft init` creates.

### Run with the charm's dependencies

`uvx` runs `ops-tools` in a separate environment that has Ops installed. If your classes are Pydantic models, install the `pydantic` extra too:

```text
uvx --from 'ops-tools[pydantic]' ops-tools generate-config
```

If `src/charm.py` imports any other packages, run `ops-tools` in the charm's own environment instead. For example, if you manage the charm's dependencies with uv:

```text
uv run --with ops-tools ops-tools generate-config
```

### Choose the classes

To use different classes, give `--class` one of:

- The name of a class in `src/charm.py`.
- A regular expression that matches the names of classes in `src/charm.py`.
- `module:Class`, for a class in another module. The module can be in the charm's `src` directory or a charm library in the `lib` directory.

You can give `--class` more than once. For example:

```text
uvx ops-tools generate-config --class Config --class workload:WorkloadConfig
uvx ops-tools generate-actions --class '.+Action' --class 'charms.backups.v0.backups:.+Action'
```

### Write to a different file

`ops-tools` works on `charmcraft.yaml` in the current directory. To use a different directory, give the charm's root directory with `--path`. To use a different file in that directory, give the file name with `--out`. For example:

```text
uvx ops-tools generate-actions --path charms/machine/ --out actions.yaml
```

If the file is called `actions.yaml` or `config.yaml`, `ops-tools` writes the YAML in the format of that file. All of `actions.yaml` is generated. In `config.yaml`, `ops-tools` replaces the `options` section and leaves the rest of the file as it is.

To print the YAML instead of writing it to a file, use `--out -`.

## Check that the YAML is up to date

To check that the YAML in `charmcraft.yaml` matches the classes, add `--check`:

```text
uvx ops-tools generate-config --check
uvx ops-tools generate-actions --check
```

With `--check`, `ops-tools` doesn't change any files. If the file doesn't match the generated YAML, `ops-tools` prints a diff and exits with status 1. Run these commands in CI or in a pre-commit hook, so that the YAML can't drift from the classes.

See more:

- [](ops.CharmBase.load_config)
- [](ops.ActionEvent.load_params)
