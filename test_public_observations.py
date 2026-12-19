"""No-network tests using synthetic photos and a mocked checkpoint runtime."""
from datetime import datetime
from hashlib import sha256
from importlib import import_module, util
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import zipfile

from PIL import Image, ImageDraw

import crack_ml
from inspection_report import build_inspection_pdf

# The geometry can be tested without booting a Streamlit server. If installed,
# import the real frontend package; otherwise supply only its dialog decorator.
if util.find_spec("streamlit"):
    app = import_module("app")
else:
    st = ModuleType("streamlit")
    st.dialog = lambda *args, **kwargs: lambda fn: fn
    components = ModuleType("streamlit.components")
    v1 = ModuleType("streamlit.components.v1")
    v1.html = MagicMock()
    stubs={"streamlit": st, "streamlit.components": components, "streamlit.components.v1": v1}
    sys.modules.update(stubs)
    try:
        app = import_module("app")
    finally:
        for name in stubs:
            sys.modules.pop(name, None)


class PhotoObservations(unittest.TestCase):
    def test_blank_and_synthetic_line_do_not_write_or_measure(self):
        blank = Image.new("RGB", (240, 160), (220, 220, 220))
        striped = blank.copy()
        ImageDraw.Draw(striped).line((120, 15, 120, 145), fill=(30, 30, 30), width=4)
        with patch.object(app, "predict_image", return_value=None), \
                patch.object(Image.Image, "save", side_effect=AssertionError("unexpected image save")), \
                patch.object(Path, "write_bytes", side_effect=AssertionError("unexpected write")):
            empty = app.analyze_photo(blank)
            result = app.analyze_photo(striped)
        self.assertEqual(empty["observation"], "No clear pattern identified")
        self.assertEqual(result["observation"], "Mostly vertical lines")
        self.assertNotIn("estimated_width_mm", result["classification"])
        self.assertNotIn("requires_professional_review", result["classification"])
        self.assertIn("preview_hotspot", result)

    def test_model_disagreement_never_overrides_geometry_with_diagnosis(self):
        synthetic = Image.new("RGB", (240, 160), (220, 220, 220))
        ImageDraw.Draw(synthetic).line((120, 15, 120, 145), fill=(30, 30, 30), width=4)
        with patch.object(app, "predict_image", return_value={"primary_type": "horizontal", "primary_confidence": .95}):
            result = app.analyze_photo(synthetic)
        self.assertEqual(result["classification"]["primary_type"], "inconclusive")
        self.assertIsNone(result["preview_hotspot"])

    def test_upload_is_bounded_and_strips_image_metadata(self):
        source = Image.new("RGB", (40, 40), "white")
        exif=Image.Exif()
        exif[305]="private metadata sample"
        jpeg=BytesIO()
        source.save(jpeg,format="JPEG",exif=exif)
        self.assertFalse(app.decode_photo(jpeg.getvalue()).info)
        with patch.object(app, "MAX_UPLOAD_BYTES", 5):
            with self.assertRaisesRegex(ValueError, "smaller"):app.decode_photo(jpeg.getvalue())
        with patch.object(app, "MAX_UPLOAD_PIXELS", 100):
            with self.assertRaisesRegex(ValueError, "24 megapixels"):app.decode_photo(jpeg.getvalue())
        tif=BytesIO()
        source.save(tif,format="TIFF")
        with self.assertRaisesRegex(ValueError, "single JPG"):app.decode_photo(tif.getvalue())

    def test_pdf_text_is_explicitly_observational(self):
        image=Image.new("RGB",(100,100),"white")
        pdf=build_inspection_pdf(image,"Brick / block",{
            "generated_at": datetime(2026,12,19), "observation":"Mostly vertical lines", "method":"Image geometry",
            "classification":{"primary_confidence": .99, "requires_professional_review": False},
        })
        self.assertTrue(pdf.startswith(b"%PDF-"))
        if not shutil.which("pdftotext"):self.skipTest("pdftotext unavailable")
        text=subprocess.check_output(["pdftotext","-","-"],input=pdf).decode()
        for phrase in ("Mostly vertical lines","No physical dimensions","Not a structural assessment",
                       "qualified structural engineer"):
            self.assertIn(phrase,text)
        for phrase in ("DIY","Classification confidence","Severity:","Recommended action","%", "repair options"):
            self.assertNotIn(phrase,text)
        self.assertNotRegex(text,r"\b\d+([.]\d+)?\s*mm\b")


class CheckpointTrust(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/"verified.pt"
        with zipfile.ZipFile(self.path,"w") as archive:
            archive.writestr("archive/data.pkl",b"test only; deserializer is mocked")
        digest=sha256(self.path.read_bytes()).hexdigest()
        self.env={"WALLCRACK_TRUSTED_MODEL":str(self.path),"WALLCRACK_TRUSTED_MODEL_SHA256":digest}
        self.tensor=type("FakeTensor",(),{
          "layout":"strided","device":SimpleNamespace(type="cpu"),"shape":(6,10),"dtype":"float32",
          "is_floating_point": lambda self: True,
        })
        self.model=MagicMock()
        self.model.state_dict.return_value={"classifier":self.tensor()}
        self.torch=SimpleNamespace(__version__="2.15.0+cpu",Tensor=self.tensor,strided="strided",
         load=MagicMock(return_value={"class_names":crack_ml.CLASS_NAMES.copy(),
                                    "validation_accuracy": .91, "model_version":"trusted01",
                                    "model_state_dict":{"classifier":self.tensor()}}),
         isfinite=MagicMock(return_value=MagicMock()))
        self.torch.isfinite.return_value.all.return_value.item.return_value=True

    def test_verified_explicit_weights_only_and_strict_state(self):
        with patch.object(crack_ml,"TORCH_AVAILABLE",True), patch.object(crack_ml,"torch",self.torch,create=True), \
             patch.dict(os.environ,self.env,clear=True), patch.object(crack_ml,"build_model",return_value=self.model):
            actual=crack_ml._load_trusted_model()
        self.assertEqual(actual,(self.model,"trusted01"))
        self.assertEqual(self.torch.load.call_args.kwargs,{"map_location":"cpu","weights_only":True})
        self.model.load_state_dict.assert_called_once()
        self.assertTrue(self.model.load_state_dict.call_args.kwargs["strict"])

    def test_never_deserializes_default_untrusted_legacy_or_mismatched_hash(self):
        with patch.object(crack_ml,"TORCH_AVAILABLE",True), patch.object(crack_ml,"torch",self.torch,create=True):
            with patch.dict(os.environ,{},clear=True):
                self.assertIsNone(crack_ml._load_trusted_model())
            with patch.dict(os.environ,{**self.env,"WALLCRACK_TRUSTED_MODEL_SHA256":"0"*64},clear=True):
                self.assertIsNone(crack_ml._load_trusted_model())
            with patch.dict(os.environ,self.env,clear=True), patch.object(crack_ml,"MODEL_PATH",self.path):
                self.assertIsNone(crack_ml._load_trusted_model())
            self.torch.__version__="2.14.1"
            with patch.dict(os.environ,self.env,clear=True):self.assertIsNone(crack_ml._load_trusted_model())
        self.torch.load.assert_not_called()

    def test_invalid_state_is_rejected(self):
        self.torch.load.return_value["model_state_dict"]["classifier"].shape=(7,10)
        with patch.object(crack_ml,"TORCH_AVAILABLE",True), patch.object(crack_ml,"torch",self.torch,create=True), \
             patch.dict(os.environ,self.env,clear=True), patch.object(crack_ml,"build_model",return_value=self.model):
            self.assertIsNone(crack_ml._load_trusted_model())
        self.model.load_state_dict.assert_not_called()


if __name__=="__main__":unittest.main()
