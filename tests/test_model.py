import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms import v2
from model import Model, SmallGateCNN


@pytest.fixture
def classifier(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(7)
    weights = tmp_path/'small.pth'
    torch.save({'state_dict': SmallGateCNN().state_dict(), 'fold': 1}, weights)
    return Model(weights, device='cpu')


def test_preprocessing_matches_notebook(classifier):
    image = Image.fromarray(np.random.default_rng(42).integers(0,256,(321,127,3),dtype=np.uint8))
    original = v2.Compose([v2.ToImage(), v2.Grayscale(num_output_channels=3),
        v2.ToDtype(torch.uint8, scale=True), v2.Resize((256,256)), v2.CenterCrop(224),
        v2.ToTensor(), v2.ToDtype(torch.float32, scale=True),
        v2.Normalize([.485,.456,.406],[.229,.224,.225])])
    torch.testing.assert_close(classifier.preprocess(image), original(image.convert('L').convert('RGB')), rtol=0, atol=0)


def test_uint8_dark_image_keeps_its_scale(classifier, monkeypatch):
    seen=[]
    def capture(images):
        seen.append(np.asarray(images[0]))
        return [{'label':'closed'}]
    monkeypatch.setattr(classifier, 'predict_pil', capture)
    classifier.predict([torch.ones((3,4,4),dtype=torch.uint8)])
    assert np.max(seen[0]) == 1


@pytest.mark.parametrize('bad', [torch.full((3,8,8), float('nan')), torch.zeros(3,0,8), torch.zeros(4,8,8), torch.full((3,8,8), -1.)])
def test_bad_inputs_rejected(classifier,bad):
    with pytest.raises(ValueError): classifier.predict([bad])


def test_checkpoint_and_probabilities(classifier):
    assert classifier.architecture == 'smallgatecnn'
    assert classifier.predict([]) == []
    result = classifier.predict_pil([Image.new('RGB',(100,140),'white')])[0]
    assert set(result['probabilities']) == {'closed','open'}
    assert sum(result['probabilities'].values()) == pytest.approx(1,abs=1e-6)
