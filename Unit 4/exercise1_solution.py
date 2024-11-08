import os
import sys
import torch
import torchvision.transforms as T
from PIL import Image as PILImage
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import cv2

# Import the custom model loading function
current_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(current_dir)
from detr_model import load_model

# Path to your local model weights
local_model_path = '/home/user/ros2_ws/src/transformers/transformers/detection_model.pth'

# Load model
detr = load_model(local_model_path)

# Define image transformation
transform = T.Compose([
    T.Resize(800),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Box processing functions
def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(1)
    return torch.stack([(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)], dim=1)

def rescale_bboxes(out_bbox, size):
    img_w, img_h = size
    b = box_cxcywh_to_xyxy(out_bbox)
    return (b * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)).int().tolist()

COCO_CLASSES = [
    "N/A", "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "TV", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]

class ObjectDetectionNode(Node):
    def __init__(self):
        super().__init__('object_detection_node_exercise_1')
        self.subscription = self.create_subscription(
            Image,
            '/leo/camera/image_raw',
            self.image_callback,
            10
        )
        print("ObjectDetectionNode initialized. Waiting for images...")


    def image_callback(self, msg):
        print("Received image message.")
        
        # Handle image encoding
        if msg.encoding == "rgb8":
            np_arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
            cv_image = np_arr  # Keep as RGB
            print("Image encoding rgb8 retained as RGB.")
        elif msg.encoding == "bgr8":
            np_arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
            cv_image = cv2.cvtColor(np_arr, cv2.COLOR_BGR2RGB)  # Convert to RGB
            print("Image encoding bgr8 converted to RGB.")
        else:
            self.get_logger().warning(f"Unsupported encoding: {msg.encoding}")
            return

        H, W, _ = cv_image.shape
        cropped_cv_image = cv_image[:int(H * 0.6), :]

        # Convert to PIL image for transformation
        pil_image = PILImage.fromarray(cropped_cv_image)
        print(f"PIL Image mode (should be RGB): {pil_image.mode}")

        # Apply the transformation and send to model
        input_tensor = transform(pil_image).unsqueeze(0)

        # Model inference
        with torch.no_grad():
            outputs = detr(input_tensor)
        print("Model inference completed.")

        # Process model outputs
        probas = outputs['pred_logits'].softmax(-1)[0, :, :-1]
        keep = probas.max(-1).values > 0.9
        bboxes_scaled = rescale_bboxes(outputs['pred_boxes'][0, keep], pil_image.size)

        print(f"Detected {len(bboxes_scaled)} objects.")
        for bbox, prob in zip(bboxes_scaled, probas[keep].max(-1).values):
            class_idx = probas[keep].argmax(-1)[0]
            class_name = COCO_CLASSES[class_idx.item()]
            print(f"Detected {class_name} with confidence {prob.item():.2f}")

            # Draw bounding box and label on the image
            adjusted_bbox = [bbox[0], bbox[1], bbox[2], bbox[3]]
            cv2.rectangle(np_arr, (adjusted_bbox[0], adjusted_bbox[1]), (adjusted_bbox[2], adjusted_bbox[3]), (0, 255, 0), 2)
            cv2.putText(np_arr, f'{class_name}: {prob:.2f}', (adjusted_bbox[0], adjusted_bbox[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Convert RGB image back to BGR for OpenCV display
        output_image = cv2.cvtColor(np_arr, cv2.COLOR_RGB2BGR)
        output_image = cv2.resize(output_image, (800, 800))
        cv2.imshow("Detected Objects", output_image)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = ObjectDetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()
    cv2.destroyAllWindows()
    print("ROS shutdown and OpenCV windows closed.")

if __name__ == '__main__':
    main()