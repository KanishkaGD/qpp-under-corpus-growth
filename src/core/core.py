import click

from core.cli.create_dbpedia import create_dbpedia

try:
    from core.cli.prepare import prepare
except (ImportError, ModuleNotFoundError):
    prepare = None

try:
    from core.cli.create import create
except (ImportError, ModuleNotFoundError):
    create = None

try:
    from core.cli.huggingface.hf_push import hf_push
except (ImportError, ModuleNotFoundError):
    hf_push = None


@click.group()
def main():
    """
    CoRE

    Scripts for creating the CoRE dataset collection.
    """
    pass


main.add_command(create_dbpedia)

if prepare is not None:
    main.add_command(prepare)
if create is not None:
    main.add_command(create)
if hf_push is not None:
    main.add_command(hf_push)


if __name__ == "__main__":
    main()
