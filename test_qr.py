import cv2

p = r"C:\Users\mddha\Desktop\My Projects\Major-Project\Project Requirements\Inputs\QR Code\https_www_google_com_ (1).png"

im = cv2.imread(p)

print("Image loaded:", im is not None)

if im is not None:
    print("Image shape:", im.shape)

    detector = cv2.QRCodeDetector()
    decoded, points, _ = detector.detectAndDecode(im)

    print("Decoded:", repr(decoded))
    print("QR detected:", points is not None)
else:
    print("IMAGE LOAD FAILED")