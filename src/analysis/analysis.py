import click

try:
    from analysis.cli.evaluate import evaluate
except (ImportError, ModuleNotFoundError):
    evaluate = None

try:
    from analysis.cli.visualize.qpp_delta_corr_batch import qpp_delta_corr_batch
except (ImportError, ModuleNotFoundError):
    qpp_delta_corr_batch = None

try:
    from analysis.cli.visualize.query_delta_heatmap import query_delta_heatmap
except (ImportError, ModuleNotFoundError):
    query_delta_heatmap = None



@click.group()
def main():
    """
    Analysis

    Studying the correlation between dataset complexity and retrieval performance.
    """
    pass


@click.group()
def visualize():
    """
    Visualize the results of the experiments.
    """
    pass


main.add_command(visualize)
if evaluate is not None:
    main.add_command(evaluate)

if qpp_delta_corr_batch is not None:
    visualize.add_command(qpp_delta_corr_batch)
if query_delta_heatmap is not None:
    visualize.add_command(query_delta_heatmap)


if __name__ == "__main__":
    main()
