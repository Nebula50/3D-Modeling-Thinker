import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import pytest
from cloud_photo import segment


def test_seeded_segmentation():
    pytest.importorskip('cv2')
    rgb=np.full((100,120,3),220,np.uint8);rgb[25:75,35:85]=[50,80,120]
    truth=np.zeros((100,120),bool);truth[25:75,35:85]=True
    mask=segment(rgb,[20,10,100,90],[[60,50,5]],[[25,15,3]])
    assert np.count_nonzero(mask & truth)/np.count_nonzero(mask | truth)>.98


def test_reject_bad_box():
    pytest.importorskip('cv2')
    with pytest.raises(ValueError):segment(np.zeros((10,10,3),np.uint8),[0,0,10,10])
