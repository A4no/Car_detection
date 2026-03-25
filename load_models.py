import pickle
from ultralytics import YOLO

class Models:
    def Color_prediction(self):
        with open('models_create/models/color_model.pkl', 'rb') as f:
            color_model = pickle.load(f)
        return color_model
    def Type_prediction(self):
        with open('models_create/models/type_pred.pkl', 'rb') as f:
            type_model = pickle.load(f)
        return type_model
    def Car_detection_model(self):
        path = 'runs/detect/runs/train/lp_detect5/weights/best.pt'
        model = YOLO(path)

        return model