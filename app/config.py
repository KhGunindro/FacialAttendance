# GStreamer pipeline (VERIFIED)
GST_PIPELINE = (
    "udpsrc port=5000 caps=application/x-rtp,media=video,"
    "encoding-name=H264,payload=96,clock-rate=90000 ! "
    "rtpjitterbuffer ! "
    "rtph264depay ! "
    "decodebin ! "
    "videoconvert ! "
    "video/x-raw,format=BGR ! "
    "appsink name=appsink max-buffers=1 drop=true"
)
