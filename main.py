import os
import cv2
import numpy as np
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
from dotenv import load_dotenv
from load_models import Models
load_dotenv()
TOKEN = os.getenv('api_key')

# Load models
all_models = Models()
car_detection_model = all_models.Car_detection_model() # YOLO մոդել մեքենաների հայտնաբերման համար
type_model = all_models.Type_prediction()
color_model = all_models.Color_prediction()

# Labels
dataset_path = 'DATA/Car_color_dataset'
if os.path.exists(dataset_path):
    n = os.listdir(dataset_path)
    labels_color = {i: n[i] for i in range(len(n))}
else:
    labels_color = {0: "Անհայտ"}

labels_type = {
    0: "Sedan",
    1: "SUV",
    2: "Truck",
    3: "Hatchback"
}

# Start command
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text('Ողջույն! Ուղարկիր մեքենայի նկար 🚗')

# Handle photo
async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        photo = update.message.photo[-1]
        new_file = await context.bot.get_file(photo.file_id)
        file_path = "temp_car_image.jpg"
        await new_file.download_to_drive(file_path)

        # Original image
        original_img = cv2.imread(file_path)
        if original_img is None:
            await update.message.reply_text("Չհաջողվեց կարդալ նկարը ❌")
            return

        # YOLO detection
        results = car_detection_model.predict(file_path)
        confidence = None
        for r in results:
            boxes = r.boxes  # detected boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])

                # Draw bounding box
                cv2.rectangle(original_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(original_img, f"Car {confidence:.2f}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # Crop car for prediction
                car_img = original_img[y1:y2, x1:x2]
                car_img = cv2.cvtColor(car_img, cv2.COLOR_BGR2RGB)
                car_img = cv2.resize(car_img, (200, 200))
                car_img = car_img / 255.0
                car_img = np.expand_dims(car_img, axis=0)
                

                # Predict color & type
            color_pred = color_model.predict(car_img)
            type_pred = type_model.predict(car_img)
            predicted_color = labels_color.get(np.argmax(color_pred), "Անհայտ")
            predicted_type = labels_type.get(np.argmax(type_pred), "Անհայտ")

            await update.message.reply_text(
                f"🎨 Գույն: {predicted_color}\n🚘 Տեսակ: {predicted_type}\nConfidence: {confidence:.2f}"
            )

        # Save result image with boxes
        output_path = "result.jpg"
        cv2.imwrite(output_path, original_img)
        await update.message.reply_photo(photo=open(output_path, "rb"))

    except Exception as e:
        await update.message.reply_text(f"Սխալ տեղի ունեցավ ❌\n{str(e)}")

    finally:
        if os.path.exists(file_path):
            os.remove(file_path)
        if os.path.exists("result.jpg"):
            os.remove("result.jpg")

# Run bot
if __name__ == '__main__':
    app = ApplicationBuilder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    print("Բոտը միացված է... 🚀")
    app.run_polling()