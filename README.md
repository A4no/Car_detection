Car Analytics & Detection System
This project is a comprehensive computer vision pipeline designed to detect cars, identify their models (names), and recognize their colors using state-of-the-art Deep Learning techniques. The system is integrated with a Telegram Bot for real-time interaction.

🌟 Key Features
Object Detection: Powered by YOLOv8 (Ultralytics) for high-speed car and license plate detection.

Attribute Recognition: Classification models to identify the Brand/Name and Color of the detected vehicles.

Hardware Optimized: Automatic switching between GPU (CUDA) and CPU for maximum performance.

Interactive Interface: A fully functional Telegram Bot to process images and return detection results.

📂 Project Structure
main.py: The entry point of the application; manages the Telegram Bot logic.

models_create/: Contains the source code and training scripts for all custom models.

model/: Storage for all trained and serialized model files.

Data/: Local repository for datasets, including images and labels.

load_models.py: A dedicated utility script to initialize and load all models into memory efficiently.

_device.py: Hardware abstraction layer that checks for available computing resources (CUDA/CPU).

dataset.yaml: Configuration file defining paths and classes for the YOLO training process.

create_yolo_model.ipynb: Interactive notebook used for experimentation and training the YOLO model.

runs/detect/train/lp_detect5/weights/best.pt: The final, optimized weights for the License Plate/Car detection model.

🛠 Tech Stack
Language: Python

Deep Learning: PyTorch, TensorFlow, Keras

Computer Vision: OpenCV, Ultralytics (YOLOv8)

Data Science: NumPy, Jupyter Notebook

Deployment: Telegram Bot API

🚀 How it Works
Environment Check: The system uses _device.py to detect if a GPU is available to speed up inference.

Model Loading: load_models.py pulls the trained weights from the model/ and runs/ directories.

Inference: When an image is provided via the Telegram Bot, YOLO detects the car's bounding box.

Classification: The cropped image of the car is passed through the color and name recognition models.

Output: The bot replies with the detected car's name, color, and a processed image highlighting the detection.