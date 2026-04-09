from paddleocr import DocImgOrientationClassification

model = DocImgOrientationClassification(model_name="PP-LCNet_x1_0_doc_ori",model_dir="/home/cntt/.paddlex/official_models/PP-LCNet_x1_0_doc_ori")
image_path="../temp_processing/9755c1dd-9660-47eb-a674-facb667ae6dd/pages/page_1.jpg"
output = model.predict(image_path, batch_size=1)
for res in output:
    a=res.get("label_names")[0]
    print(type(a))
    # res.print(json_format=True)

    # res.save_to_json("../temp_processing/output/res.json")
    
# from PIL import Image

# # Open the image
# img = Image.open(image_path)

# rot_90 = img.transpose(Image.ROTATE_90)

# # Save or display the rotated image
# rot_90.save("/home/cntt/OCR_CELERY/temp_processing/9755c1dd-9660-47eb-a674-facb667ae6dd/pages/rotated_image_pillow.jpg")
# # rotated_img.show()


