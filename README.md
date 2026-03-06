# LIO-SEGMOT-CPU
Run LIO-SEGMOT just from detection file!

1. First, You can download the kitti bag from the official [LIO-SEGMOT](https://github.com/StephLin/LIO-SEGMOT).
2. Then, You should modify the config param in [params_kitti.yaml](./config/params_kitti.yaml):
   seqID: "0001"
   detectionPath: "/home/ubuntu/fsq/liosegmot_ws/pointrcnn"
   saveTrackingPath: "/home/ubuntu/fsq/liosegmot_ws/tracking_results"
Note that, the seqID should match the kitti dataset sequences. It will read the detection file according to the kitti bag sequences.
3. Finally, you can build this ros project, and launch the kitti_run.launch.
