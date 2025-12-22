import click

from corect.cli.evaluate import evaluate
from corect.cli.visualize.correlation_scatter import scatter_plot
from corect.cli.visualize.heatmap import heatmap
from corect.cli.visualize.line_chart import line_chart
from corect.cli.visualize.plot_hyperparam import plot_hyperparam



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


main.add_command(evaluate)

main.add_command(visualize)
visualize.add_command(heatmap)
visualize.add_command(line_chart)
visualize.add_command(scatter_plot)
visualize.add_command(plot_hyperparam)


if __name__ == "__main__":
    main()
