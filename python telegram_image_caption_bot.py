from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, ContextTypes, filters
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import io
import logging
logging.basicConfig(level=logging.INFO)


# Load the model once
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# /start command
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "✨ *Welcome to Pictospeak Bot!* ✨\n"
        "📸 Upload an image & let me do the magic 🪄\n",
        parse_mode="Markdown"
    )


# Handle image messages
async def image_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Debug line: shows in your PyCharm console whenever a photo/document is received
    print("📸 Received an image!")

    # Let the user know the bot is working
    await update.message.reply_text("Got your image! Generating caption... please wait ⏳")

    photo_bytes = None
    if update.message.photo:  # Sent as photo
        photo_file = await update.message.photo[-1].get_file()
        photo_bytes = await photo_file.download_as_bytearray()
    elif update.message.document:  # Sent as document (file)
        photo_file = await update.message.document.get_file()
        photo_bytes = await photo_file.download_as_bytearray()

    # Open image
    image = Image.open(io.BytesIO(photo_bytes)).convert("RGB")

    # Generate caption
    inputs = processor(images=image, return_tensors="pt")
    out = model.generate(**inputs)
    caption = processor.decode(out[0], skip_special_tokens=True)

    # Reply with caption
    await update.message.reply_text(f"Caption: {caption}")


def main():
    TOKEN = "8142712886:AAEOITRdvM12-TGcBk1aB_rS7jeIxHtrd78"

    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    # Handles both normal photos and image documents
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, image_handler))

    print("Bot is running...")
    app.run_polling()

if __name__ == "__main__":
    main()
