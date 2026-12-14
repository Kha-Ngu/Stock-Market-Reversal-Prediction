import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reversalwatch.plots import finish


def test_headless_figure_creation(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([1,2],[3,4])
    manifest=[]
    finish(fig, tmp_path, 'smoke', 'Test caption', manifest)
    assert manifest[0]['figure'] == 'smoke'
    assert (tmp_path/'outputs'/'figures'/'smoke.png').stat().st_size > 1000
