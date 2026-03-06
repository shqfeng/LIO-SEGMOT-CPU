# 2019/06/08
# @ whd
# @ function: Align the time and the corresponding file
# @ 注：输入的文件夹下文件与时间文本中的顺序和数目应对应
import os
import re
import datetime as dt
#test
#filedir="D:/data/KITTI/20110926/2011_09_26_drive_0027_sync/image_03/data"
#timepath="D:/data/KITTI/20110926/2011_09_26_drive_0027_sync/image_03/timestamps.txt"
#outdir="D:/data/KITTI/20110926/2011_09_26_drive_0027_sync/image_03"

# 获取当前目录绝对路径
abs_dir=os.getcwd()
# abs_dir="G:/dataSet/kitti/rawData/kitti/2011_10_03/2011_10_03_drive_0047_sync"
print("the running path is:\n %s" %(abs_dir))
p_dirs=os.listdir(abs_dir) #子目录

for now_dir in p_dirs:
    if(".py" in now_dir):
        continue
    if(".txt" in now_dir):
        continue
    if("gt" in now_dir):
        continue
    # 更新工作目录名
    now_dir=abs_dir+"/"+now_dir

    filedir=now_dir+"/data"
    timepath=now_dir+"/timestamps.txt"
    outdir=now_dir
    
    tf=open(timepath)
    outpath=outdir+"/align_ros.txt"
    outf=open(outpath,"w")
    
    # 读取目录下的文件/子目录 
    # root-当前目录路径，dirs-当前路径下所有子目录，files-当前路径下所有非目录子文件
    # for root, dirs, files in os.walk(filedir):
    #     for file in files:
    #         line=tf.readline()
    #         if(line==""):
    #             print("Error!Please Check the time input!\n")
    #             break
    #         ros_time = dt.datetime.strptime(line[:-4], '%Y-%m-%d %H:%M:%S.%f').timestamp()
    #         outf.writelines("%20.9f%s%s\n" % (ros_time*1e9, ",", file))
    i = 0
    while True:
        line=tf.readline()
        if(line==""):
            print("Error!Please Check the time input!\n")
            break
        if not line:
            break
        ros_time = dt.datetime.strptime(line[:-4], '%Y-%m-%d %H:%M:%S.%f').timestamp()
        outf.writelines("%20.9f%s%06d%s\n" % (ros_time*1e9, ",", i,".txt"))
        i = i+1
        
    outf.close()
    tf.close()
    print("The aligned file:\n %s"%(outpath))

print("Success Alignment!\n")
