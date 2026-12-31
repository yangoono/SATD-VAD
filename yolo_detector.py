from ultralytics import YOLO
import cv2

class OpenVocabDetector:
    def __init__(self, model_id='yolov8l-world.pt'):
        """
        Initialize the YOLO-World open-vocabulary detector.
        """
        print(f"[Init] Loading visual foundation model {model_id}...")
        self.model = YOLO(model_id)
        
    def set_vocabulary(self, classes):
        """
        Update the detector's active open-vocabulary class list.
        """
        # Move model to CPU during text encoding to avoid Ultralytics device mismatch, then restore
        import torch
        device = next(self.model.model.parameters()).device
        self.model.to('cpu')
        
        self.model.set_classes(classes)
        
        self.model.to(device)
        print(f"[YOLO-World] Vocabulary updated to: {classes} (ready on {device})")
        
    def track(self, image_path, conf=0.1):
        """
        Run ByteTrack multi-frame object tracking on a single frame.
        """
        results = self.model.track(image_path, persist=True, conf=conf, save=False, verbose=False)
        return results[0]

    def detect(self, image_path, conf=0.1):
        """Single frame static detection"""
        results = self.model.predict(image_path, conf=conf, save=False, verbose=False)
        return results[0]

    def detect_batch(self, images, conf=0.1):
        """Multi-frame batch static detection"""
        if not images:
            return []
        return self.model.predict(images, conf=conf, save=False, verbose=False)

if __name__ == "__main__":
    # Simple initialization test
    detector = OpenVocabDetector()
    detector.set_vocabulary(["person", "bicycle", "backpack"])
    print("[Success] YOLO-World foundation initialized successfully!")
