import cv2
import mediapipe as mp
import numpy as np

# Initialize Mediapipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def create_spidey_texture():
    """Generates a procedural Spiderman-style mask texture."""
    tex = np.zeros((500, 500, 3), dtype=np.uint8)
    tex[:] = (20, 20, 180) # Dark Red base
    # Draw web lines
    for i in range(0, 500, 40):
        cv2.line(tex, (i, 0), (500-i, 500), (0, 0, 0), 1)
        cv2.line(tex, (0, i), (500, 500-i), (0, 0, 0), 1)
    # Draw eye spots (white)
    cv2.ellipse(tex, (150, 200), (50, 80), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(tex, (350, 200), (50, 80), 0, 0, 360, (255, 255, 255), -1)
    return tex

# Prepare texture and landmarks
mask_tex = create_spidey_texture()
# Simplified face indices for the "mask" area
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

cap = cv2.VideoCapture(0)

print("Starting... Press 'ESC' to quit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # 1. GENERATE COORDINATES
            points = []
            for idx in FACE_OVAL:
                lm = face_landmarks.landmark[idx]
                points.append([int(lm.x * w), int(lm.y * h)])
            points = np.array(points, np.int32)

            # 2. THE BLUE GLOW (AURA)
            # Create a black image with the face shape filled white
            mask_bg = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mask_bg, points, 255)
            
            # Create the glow layer (Cyan/Blue)
            glow_layer = np.zeros_like(frame)
            glow_layer[:] = (255, 200, 0) # BGR for Cyan-Blue
            
            # Blur the mask to create the "smoke/glow" spread
            glow_mask = cv2.GaussianBlur(mask_bg, (101, 101), 0)
            # Make the glow stronger outside the face
            glow_mask = cv2.subtract(glow_mask, mask_bg) 
            
            # Apply glow to frame
            glow_final = cv2.bitwise_and(glow_layer, glow_layer, mask=glow_mask)
            frame = cv2.addWeighted(frame, 1, glow_final, 0.8, 0)

            # 3. APPLY THE MASK OVERLAY
            # We create a seamless clone or a simple overlay for the mask
            mask_overlay = np.zeros_like(frame)
            cv2.fillConvexPoly(mask_overlay, points, (20, 20, 160)) # Red tint
            
            # Simple web-line logic on the face
            for i in range(len(points)-1):
                cv2.line(frame, tuple(points[i]), tuple(points[i+1]), (0,0,0), 1)
            
            # Add Eyes
            L_eye = face_landmarks.landmark[159]
            R_eye = face_landmarks.landmark[386]
            cv2.circle(frame, (int(L_eye.x*w), int(L_eye.y*h)), 15, (255,255,255), -1)
            cv2.circle(frame, (int(R_eye.x*w), int(R_eye.y*h)), 15, (255,255,255), -1)
            cv2.circle(frame, (int(L_eye.x*w), int(L_eye.y*h)), 16, (0,0,0), 2)
            cv2.circle(frame, (int(R_eye.x*w), int(R_eye.y*h)), 16, (0,0,0), 2)

    cv2.imshow('Spider-Man 3D Simulation', frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()