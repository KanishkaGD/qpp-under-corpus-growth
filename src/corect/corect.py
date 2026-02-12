import click

try:
    from corect.cli.evaluate import evaluate
except (ImportError, ModuleNotFoundError):
    evaluate = None

try:
    from corect.cli.visualize.correlation_scatter import scatter_plot
except (ImportError, ModuleNotFoundError):
    scatter_plot = None

try:
    from corect.cli.visualize.heatmap import heatmap
except (ImportError, ModuleNotFoundError):
    heatmap = None

try:
    from corect.cli.visualize.line_chart import line_chart
except (ImportError, ModuleNotFoundError):
    line_chart = None

try:
    from corect.cli.visualize.plot_hyperparam import plot_hyperparam
except (ImportError, ModuleNotFoundError):
    plot_hyperparam = None

try:
    from corect.cli.visualize.qpp_correlation import qpp_corr
except (ImportError, ModuleNotFoundError):
    qpp_corr = None

try:
    from corect.cli.visualize.qpp_delta_correlation import qpp_delta_corr
except (ImportError, ModuleNotFoundError):
    qpp_delta_corr = None

try:
    from corect.cli.visualize.qpp_delta_corr_batch import qpp_delta_corr_batch
except (ImportError, ModuleNotFoundError):
    qpp_delta_corr_batch = None

try:
    from corect.cli.visualize.qpp_delta_corr_batch import qpp_delta_corr_latex
except (ImportError, ModuleNotFoundError):
    qpp_delta_corr_latex = None

try:
    from corect.cli.visualize.query_score_distributions import query_score_distributions
except (ImportError, ModuleNotFoundError):
    query_score_distributions = None

try:
    from corect.cli.visualize.query_delta_heatmap import query_delta_heatmap
except (ImportError, ModuleNotFoundError):
    query_delta_heatmap = None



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
if qpp_corr is not None:
    visualize.add_command(qpp_corr)
if qpp_delta_corr is not None:
    visualize.add_command(qpp_delta_corr)
if qpp_delta_corr_batch is not None:
    visualize.add_command(qpp_delta_corr_batch)
if qpp_delta_corr_latex is not None:
    visualize.add_command(qpp_delta_corr_latex)
if query_score_distributions is not None:
    visualize.add_command(query_score_distributions)
if query_delta_heatmap is not None:
    visualize.add_command(query_delta_heatmap)


if __name__ == "__main__":
    main()
