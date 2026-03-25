import cv2

# 0 is usually the ID for your built-in laptop camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

print("Camera opened! Press 'q' to close the window.")

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    # if frame is read correctly ret is True
    if not ret:
        print("Error: Can't receive frame.")
        break

    # Display the resulting frame
    cv2.imshow('Allergen Detector - Camera Feed', frame)

    # Press 'q' on the keyboard to exit
    if cv2.waitKey(1) & 0xFF == ord('x'):
        break

# When everything is done, release the capture
cap.release()
cv2.destroyAllWindows()