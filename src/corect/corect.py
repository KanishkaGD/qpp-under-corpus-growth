import click

try:
    from corect.cli.evaluate import evaluate
except (ImportError, ModuleNotFoundError):
    evaluate = None

try:
    from corect.cli.visualize.correlation_scatter import scatter_plot
    from corect.cli.visualize.heatmap import heatmap
    from corect.cli.visualize.line_chart import line_chart
    from corect.cli.visualize.plot_hyperparam import plot_hyperparam
    from corect.cli.visualize.qpp_delta_correlation import qpp_delta_corr
except (ImportError, ModuleNotFoundError):
    scatter_plot = None
    heatmap = None
    line_chart = None
    plot_hyperparam = None
    qpp_delta_corr = None



@click.group()
def main():
    """
    CoRECT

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

if heatmap is not None:
    visualize.add_command(heatmap)
if line_chart is not None:
    visualize.add_command(line_chart)
if scatter_plot is not None:
    visualize.add_command(scatter_plot)
if plot_hyperparam is not None:
    visualize.add_command(plot_hyperparam)
if qpp_delta_corr is not None:
    visualize.add_command(qpp_delta_corr)


if __name__ == "__main__":
    main()
