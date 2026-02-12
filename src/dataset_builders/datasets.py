import click

from dataset_builders.cli.create_climate_fever import create_climate_fever

try:
    from dataset_builders.cli.prepare import prepare
except (ImportError, ModuleNotFoundError):
    prepare = None

try:
    from dataset_builders.cli.create import create
except (ImportError, ModuleNotFoundError):
    create = None

try:
    from dataset_builders.cli.huggingface.hf_push import hf_push
except (ImportError, ModuleNotFoundError):
    hf_push = None


@click.group()
def main():
    """
    Datasets

    Scripts for creating dataset collections.
    """
    pass


main.add_command(create_climate_fever)

if prepare is not None:
    main.add_command(prepare)
if create is not None:
    main.add_command(create)
if hf_push is not None:
    main.add_command(hf_push)


if __name__ == "__main__":
    main()
