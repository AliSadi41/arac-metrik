import numpy as np
import pytest

from karar import ahp_agirliklar, ahp_matris


def test_esit_karsilastirma_esit_agirlik():
    r = ahp_agirliklar(ahp_matris({}, 4))
    assert np.allclose(r["agirlik"], 0.25)
    assert r["cr"] == pytest.approx(0, abs=1e-9)


def test_tutarli_matris_agirligi_geri_verir():
    w = np.array([0.4, 0.3, 0.2, 0.1])
    A = w[:, None] / w[None, :]
    r = ahp_agirliklar(A)
    assert np.allclose(r["agirlik"], w, atol=1e-6)
    assert r["lambda_max"] == pytest.approx(4, abs=1e-6)
    assert 0 <= r["cr"] < 1e-6


def test_tutarsiz_matris_yuksek_cr():
    # 1>2 (9), 2>3 (9), ama 3>1 (9): döngüsel tercih
    A = ahp_matris({(0, 1): 9, (1, 2): 9, (0, 2): 1/9, (0, 3): 1, (1, 3): 1, (2, 3): 1})
    assert ahp_agirliklar(A)["cr"] > 0.10


def test_ahp_matris_karsiliklilik():
    A = ahp_matris({(0, 1): 3})
    assert A[0, 1] == 3 and A[1, 0] == pytest.approx(1/3) and A[2, 2] == 1
