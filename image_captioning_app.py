import gradio as gr 
import numpy as np 
from PIL import Image 
from transformers import AutoProcessor, BlipForConditionalGeneration

# 1. تحميل المعالج والنموذج في البيئة العالمية عند بدء تشغيل السيرفر
print("Loading BLIP model and processor...")
processor = AutoProcessor.from_pretrained('Salesforce/blip-image-captioning-base')
model = BlipForConditionalGeneration.from_pretrained('Salesforce/blip-image-captioning-base')
print("Model loaded successfully!")

# 2. تعريف دالة معالجة وتوليد وصف الصورة
def caption_image(input_image: np.ndarray):
    try:
        # تصحيح الخطأ المطبعي من formarray إلى fromarray
        raw_image = Image.fromarray(input_image).convert('RGB')
        
        # معالجة الصورة وتحويلها إلى Tensors
        inputs = processor(images=raw_image, return_tensors='pt')
        
        # توليد رموز الوصف
        out = model.generate(**inputs, max_length=50)
        
        # فك التشفير إلى نص بشري
        caption = processor.decode(out[0], skip_special_tokens=True)
        
        return caption

    except Exception as e:
        return f"There is an error in processing: {str(e)}"    

# 3. بناء واجهة مستخدم الويب باستخدام Gradio
iface = gr.Interface(
    fn=caption_image, 
    inputs=gr.Image(),
    outputs="text",
    title="Image Captioning Application", 
    description='This is a simple web app for generating captions for images using the BLIP model.'
)

# 4. إطلاق السيرفر على المنفذ الجديد 7861
iface.launch(server_name="0.0.0.0", server_port=7869)