import cv2
import nanocamera as nano

if __name__ == '__main__':
    # create the camera instance
    camera = nano.Camera(camera_type=1, device_id=0, width=640, height=480, fps=30)  
    
    print('USB Camera ready? - ', camera.isReady())
    while camera.isReady():
        try:
            # read the camera image
            frame = camera.read()

            # resize
            frame = cv2.resize(frame, (640, 480))

            # reduce noise
            frame = cv2.GaussianBlur(frame, (5,5), 0)

            # normalize brightness
            frame = cv2.convertScaleAbs(frame, alpha=1.1, beta=10)
            
            # display the frame
            cv2.imshow("Video Frame", frame)
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break
        except KeyboardInterrupt:
            break

    # close the camera instance
    camera.release()

    # remove camera object
    del camera