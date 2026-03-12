# LIO-SEGMOT-CPU
Run LIO-SEGMOT just from detection file!

## First, You can download the kitti bag from the official [LIO-SEGMOT](https://github.com/StephLin/LIO-SEGMOT).
## Then, You should modify the config param in [params_kitti.yaml](./config/params_kitti.yaml):
   1. seqID: "0001"
   2. detectionPath: "/home/ubuntu/fsq/liosegmot_ws/pointrcnn"
   3. saveTrackingPath: "/home/ubuntu/fsq/liosegmot_ws/tracking_results"
   4. Note that, the "seqID" should match the kitti dataset sequences. It will read the detection file according to the kitti bag sequences; the "detectionPath" is the detection file path; the "saveTrackingPath" is the tracking result save path using the KITTI tracking format.
## Finally, you can build this ros project, and launch the kitti_run.launch.


Note: you should build GTSAM, use `cmake -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF ..`
