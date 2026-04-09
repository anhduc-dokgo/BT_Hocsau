
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.data import MetadataCatalog
import cv2, os

thing_classes = ["BLANK","CHUCVU", "DATE", "IMAGE", "NO", "ORG", "PHULUC", "RECEIVE", "SAOY", "SENDTO", "SIGNER", "TABLE", "TEXT", "THELOAI", "VV"]

MetadataCatalog.get("custom_test").set(thing_classes=thing_classes)
custom_metadata = MetadataCatalog.get("custom_test")


cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_1x.yaml"))
# cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))

cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(thing_classes)
cfg.MODEL.WEIGHTS = "../detectron_weights/model_final.pth"
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5

predictor = DefaultPredictor(cfg)


input_folder = "../temp_processing/"
output_folder = "./result_test"
os.makedirs(output_folder, exist_ok=True)


for filename in os.listdir(input_folder):
    if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
        continue
    
    image_path = os.path.join(input_folder, filename)
    image = cv2.imread(image_path)

    outputs = predictor(image)
    instances = outputs["instances"]

   
    valid_indices = [i for i, class_id in enumerate(instances.pred_classes.tolist()) if class_id < len(thing_classes)]
    instances = instances[valid_indices]


    v = Visualizer(image[:, :, ::-1], metadata=custom_metadata, scale=0.5, instance_mode=ColorMode.IMAGE_BW)
    out = v.draw_instance_predictions(instances.to("cpu"))
    out_img = out.get_image()[:, :, ::-1]

    cv2.imwrite(os.path.join(output_folder, filename), out_img)
    print("Processed:", filename)
