""" main analysis and plot script """
import argparse
import pathlib
import requests
import tarfile

from indimap import IndiMap
import util.dataset as dataset
import util.plotting as plotting



def manage_path():
    current_path = pathlib.Path(__file__).parent.absolute()
    graph_path = current_path / 'graphs'
    graph_path.mkdir(parents=True, exist_ok=True)
    return current_path, graph_path


# Zenodo record hosting the data archives (<name>.tar.gz)
ZENODO_URL = 'https://zenodo.org/records/23768325/files'

# archive name -> a file whose presence means the archive is already extracted
DATA_ARCHIVES = {
    'midb_data': 'dataset/mnist/standard/human.csv',
    'midb_results_standard_mnist': 'IndiMap_results/standard/mnist_rtnet/CorrMap_results.npz',
    'midb_results_standard_ecoset10': 'IndiMap_results/standard/ecoset10_rtnet/CorrMap_results.npz',
}


def download_and_extract_data(current_path, archives=tuple(DATA_ARCHIVES)):
    """ Download and extract the Zenodo archives that are not extracted yet. """
    for name in archives:
        if (current_path / DATA_ARCHIVES[name]).exists():
            continue
        tar_path = current_path / f'{name}.tar.gz'
        print(f"Downloading {name} from Zenodo, please wait ...")
        with requests.get(f'{ZENODO_URL}/{tar_path.name}?download=1', stream=True) as response:
            response.raise_for_status()
            with open(tar_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    f.write(chunk)

        print(f"Extracting {name} ...")
        with tarfile.open(tar_path, 'r:gz') as tar:
            tar.extractall(path=current_path)
        tar_path.unlink()


def init_map(variant = 'standard'):
    """ Initialize IndiMap objects for all models and datasets """
    return [
        IndiMap(dataset.get_rtnet_on_mnist(variant)),
        IndiMap(dataset.get_alexnet_on_mnist(variant)),
        IndiMap(dataset.get_resnet18_on_mnist(variant)),
        IndiMap(dataset.get_rtnet_on_ecoset10(variant)),
        IndiMap(dataset.get_alexnet_on_ecoset10(variant)),
        IndiMap(dataset.get_resnet18_on_ecoset10(variant)),
    ]


def compute(all_maps, variant='standard', load=False):
    """ Compute/load all results """
    for obj in all_maps:
        # obj.dims_map._convert_data_array()
        if load and not obj.dims_map.check_exist():
            # MNIST RTNet's PCA results (DimsMap) are not in the Zenodo archive:
            # compute and save them here (~20 s; seeded, so reproducible).
            obj.compute_dims(load_exists=False)
        obj.compute_all(load_exists=load)


def graph(all_data, path):
    """ Plot figures """
    mnists, ecosets = all_data[:3], all_data[3:]
    path = path / 'standard'
    path.mkdir(parents=True, exist_ok=True)
    plotting.plot_raw_matrix_colorbar(path)
    for expt in ['mnist', 'ecoset10']:
        if expt == 'mnist':
            data = mnists
        else:
            data = ecosets

        # plotting.plot_within_subject_consistency_in_human(expt, path)
        # plotting.plot_across_metric_correlation_in_human(expt, path)

        # plotting.plot_raincloud(data, expt, path)
        # map_mat = plotting.plot_raw_matrix(data, expt, path)
        # plotting.plot_alignment_average(map_mat, expt, path)
        # plotting.plot_alignment_variance(data, expt, path)
        # plotting.plot_across_metric_illustration(map_mat, expt, path)
        plotting.plot_best_count_distribution(data, expt, path)
        plotting.plot_best_match_freq_raw(data, expt, path)
        plotting.plot_best_match_freq_fit(data, expt, path)
        plotting.report_best_match_decay_significance(data, expt)

        # plotting.plot_top_identifiability(data, expt, path)
        # plotting.plot_top_identifiability_raw(data, expt, path)
        # plotting.plot_corr_within_metric_consistency(data, expt, path, split_by='rand')
        # plotting.plot_corr_within_metric_consistency(data, expt, path, split_by='cate')
        # plotting.plot_corr_within_metric_consistency_same_vs_other(data, expt, path, split_by='cate')
        # plotting.plot_corr_within_metric_consistency_same_vs_other(data, expt, path, split_by='rand')
        # plotting.plot_rank_within_metric_consistency(data, expt, path, split_by='rand')
        # plotting.plot_rank_within_metric_consistency(data, expt, path, split_by='cate')
        # plotting.plot_corr_across_metric_consistency(data, expt, path, split_by='rand')
        # plotting.plot_corr_across_metric_consistency(data, expt, path, split_by='cate')
        # plotting.plot_corr_across_metric_consistency_same_vs_other(data, expt, path, split_by='rand')
        # plotting.plot_corr_across_metric_consistency_same_vs_other(data, expt, path, split_by='cate')
        # plotting.plot_rank_across_metric_consistency(data, expt, path, split_by='rand')
        # plotting.plot_rank_across_metric_consistency(data, expt, path, split_by='cate')

        # raw_pred = plotting.plot_within_metric_prediction_raw(data, expt, path)
        # plotting.plot_within_metric_prediction_diff(raw_pred, expt, path)
        plotting.plot_across_metric_prediction(data, expt, path)
        # plotting.plot_pca_shuffle_comparison(data, expt, path)
        # plotting.plot_pca_cumulative_evidence_lineplot(data, expt, path)
        # plotting.plot_pca_total_variance_comparison(data, expt, path)
        # plotting.plot_pca_total_variance_comparison_split_graph(data, expt, path)
        plotting.plot_pca_summary(data, expt, path, annotate_shuffle=True)


def main():
    parser = argparse.ArgumentParser(description="Run analysis and plotting for IndiMap experiments")
    parser.add_argument('--recompute', default=False, action='store_true',
                        help='Recompute all results instead of loading')
    args = parser.parse_args()
    load = not args.recompute

    current_path, graph_path = manage_path()
    download_and_extract_data(current_path)
    standard_maps = init_map(variant='standard')
    compute(standard_maps, variant='standard', load=load)
    graph(standard_maps, graph_path)


if __name__ == "__main__":
    main()