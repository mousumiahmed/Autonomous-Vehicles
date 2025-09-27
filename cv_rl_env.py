# cv_rl_env.py
# A minimal Gym env that uses perception as observation.
# For demo: it reads images from a local folder (simulates camera frames).
# Replace the image source with your simulator camera feed for real integration.

# import gym
import gymnasium as gym
from gym import Env, spaces
import numpy as np
import cv2
import os
from perception import YOLOv5Detector, detections_to_feature_vector
import random


class CVRLToyEnv(Env):
    def __init__(self, image_folder, max_objects=5, image_size=(64, 64)):
        super(CVRLToyEnv, self).__init__()
        
        self.image_folder = image_folder
        self.max_objects = max_objects
        self.image_size = image_size

        # Load images
        self.image_files = [
            os.path.join(image_folder, f)
            for f in os.listdir(image_folder)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]
        if len(self.image_files) == 0:
            raise ValueError(f"No images in folder: {image_folder}")

        # Observation space: image flattened to 1D float32 array
        self.observation_space = spaces.Box(
            low=0, high=255,
            shape=(image_size[0]*image_size[1]*3,),
            dtype=np.float32
        )

        # Action space: 2 continuous actions in [-1,1]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32
        )

        self.current_image = None
        self.state = None

    def reset(self):
        # Pick a random image
        self.current_image = cv2.imread(random.choice(self.image_files))
        self.current_image = cv2.resize(self.current_image, self.image_size)
        # Flatten for MlpPolicy
        self.state = self.current_image.flatten().astype(np.float32)
        return self.state

    def step(self, action):
        """
        action: np.array of shape (2,), each in [-1,1]
        Example usage: scaled to environment-specific values
        """
        # Example: scale actions to [0,1] if needed
        scaled_action = 0.5 * (action + 1.0)

        # Dummy reward: distance of actions to some target
        target = np.array([0.5, 0.5])
        reward = -np.sum((scaled_action - target) ** 2)

        done = True  # one-step toy environment
        info = {}

        # next state: pick new random image
        self.current_image = cv2.imread(random.choice(self.image_files))
        self.current_image = cv2.resize(self.current_image, self.image_size)
        self.state = self.current_image.flatten().astype(np.float32)

        return self.state, reward, done, info


# class CVRLToyEnv(gym.Env):
#     """
#     Observation: detection feature vector (shape depends on max_objects)
#     Action: Continuous [steering, throttle] in ranges [-1,1] and [0,1] respectively
#     Reward: toy reward encouraging 'centered' path (based on detected lane or obstacle positions)
#     """
#     metadata = {'render.modes': ['human']}
    

#     def __init__(self, image_folder, max_objects=5):
#         super().__init__()
#         self.detector = YOLOv5Detector()
#         self.image_folder = image_folder
#         self.images = sorted([os.path.join(image_folder,f) for f in os.listdir(image_folder) if f.lower().endswith(('.png','.jpg','.jpeg'))])
#         if len(self.images)==0:
#             raise ValueError("No images in folder: "+image_folder)
#         self.idx = 0
#         self.max_objects = max_objects
#         # observation: vector of size max_objects*6
#         obs_size = max_objects*6
#         self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32)
        
#         # action: steering in [-1,1], throttle in [0,1]
#         # self.action_space = spaces.Box(low=np.array([-1.0, 0.0], dtype=np.float32),
#         #                                high=np.array([1.0, 1.0], dtype=np.float32),
#         #                                dtype=np.float32)
#         self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
#         # self.action_space = spaces.Box(
#         # low=np.array([-1.0, 0.0]),
#         # high=np.array([1.0, 1.0]),
#         # dtype=np.float32
#         # )

#     def reset(self):
#         self.idx = random.randrange(len(self.images))
#         img = cv2.imread(self.images[self.idx])
#         dets = self.detector.detect(img)
#         obs = detections_to_feature_vector(dets, img.shape, max_objects=self.max_objects)
#         # simple state
#         self._last_image = img
#         return obs

#     def step(self, action):
#         # action is [steering, throttle]
#         scaled_action = 0.5 * (action + 1.0)  # maps [-1,1] -> [0,1]

#         steering, throttle = float(action[0]), float(action[1])
#         # advance frame
#         self.idx = (self.idx + 1) % len(self.images)
#         img = cv2.imread(self.images[self.idx])
#         dets = self.detector.detect(img)
#         obs = detections_to_feature_vector(dets, img.shape, max_objects=self.max_objects)
#         # Toy reward: encourage center alignment with nearest 'person' or 'car' (if present)
#         reward = 0.0
#         if len(dets) > 0:
#             # take highest-conf object
#             top = sorted(dets, key=lambda d: d["conf"], reverse=True)[0]
#             x1,y1,x2,y2 = top["xyxy"]
#             cx = (x1 + x2) / 2.0
#             img_cx = img.shape[1]/2.0
#             # steering should be negative if object on right, positive if on left (toy)
#             error = (cx - img_cx) / img_cx  # normalized [-1,1]
#             # reward is higher when steering moves toward centering (|error - steering| small)
#             reward = -abs(error - steering)  # in [-2,0]; closer to 0 is better
#         else:
#             # if no objects, reward based on moderate throttle (not full speed)
#             reward = 1.0 - abs(throttle - 0.5)

#         done = False  # episodic behavior could be added
#         info = {"frame": self.idx}
#         self._last_image = img
#         return obs, float(reward), done, info

#     def render(self, mode='human'):
#         # display last image with bounding boxes
#         img = self._last_image.copy()
#         dets = self.detector.detect(img)
#         for d in dets:
#             x1,y1,x2,y2 = map(int, d["xyxy"])
#             cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
#             cv2.putText(img, f"{d['name']}:{d['conf']:.2f}", (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
#         cv2.imshow("CV-RL Env", img)
#         cv2.waitKey(1)

#     def close(self):
#         cv2.destroyAllWindows()
