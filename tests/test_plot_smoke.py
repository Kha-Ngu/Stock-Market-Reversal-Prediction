import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import pytest
from reversalwatch.plots import finish


def test_headless_plot_generation(tmp_path):
    fig,ax=plt.subplots();ax.plot([1,2,3],[2,1,4]);ax.set_title('Test chart')
    manifest=[];finish(fig,tmp_path,'example_figure','test chart description',manifest)
    assert manifest[0]['figure']=='example_figure'
    assert (tmp_path/'outputs'/'figures'/'example_figure.png').stat().st_size>1000
    assert (tmp_path/'outputs'/'figures'/'example_figure.pdf').stat().st_size>1000


def test_missing_model_chosen_from_unknown_configuration():
    from reversalwatch.models import make_model
    with pytest.raises(ValueError):make_model('random_forest',complexity='unknown')
