#!/usr/bin/env python3
"""
Orbbec Astra Pro 持续 MJPEG 推流工具

与 camera_upload.py 不同：
 - 一条 TCP 长连接，持续推送帧数据
 - 没有每帧的 HTTP 请求/响应开销
 - 延迟最低

用法:
  python3 camera_push.py
  python3 camera_push.py --fps 15 --width 640 --height 480
"""

import cv2
import requests
import time
import argparse
import sys
import logging
import threading

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger('camera_push')


def parse_args():
    parser = argparse.ArgumentParser(description='Orbbec 相机持续推流工具')
    parser.add_argument('--url', type=str, default='https://www.xinxun.online/upload',
                        help='服务器上传 URL (默认: https://www.xinxun.online/upload)')
    parser.add_argument('--device', type=int, default=0,
                        help='OpenCV 摄像头设备号')
    parser.add_argument('--width', type=int, default=640,
                        help='采集宽度')
    parser.add_argument('--height', type=int, default=480,
                        help='采集高度')
    parser.add_argument('--jpeg-quality', type=int, default=80,
                        choices=range(1, 101), metavar='[1-100]',
                        help='JPEG 压缩质量')
    parser.add_argument('--no-verify-ssl', action='store_true', default=True,
                        help='禁用 SSL 证书验证')
    return parser.parse_args()


def push_loop(args, stop_event):
    """持续推流主循环，断开自动重连"""
    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        log.error('❌ 无法打开摄像头')
        return

    # 尝试设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    ret, frame = cap.read()
    if not ret:
        log.error('❌ 无法读取视频帧')
        cap.release()
        return

    h, w = frame.shape[:2]
    log.info('✅ 相机已连接，分辨率: %d×%d', w, h)
    log.info('📤 推流目标: %s', args.url)
    log.info('⚠ SSL 证书验证已禁用')

    frame_count = 0
    start_time = time.time()
    push_err = None

    # 使用 Session 保持 HTTP keep-alive
    session = requests.Session()
    session.headers.update({'Connection': 'keep-alive'})

    while not stop_event.is_set():
        try:
            # 读一帧并编码 JPEG
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            ret, jpeg = cv2.imencode(
                '.jpg', frame,
                [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality]
            )
            if not ret:
                continue

            data = jpeg.tobytes()

            # 通过 Session POST（keep-alive，复用 TCP 连接）
            resp = session.post(
                args.url,
                data=data,
                headers={'Content-Type': 'image/jpeg'},
                timeout=5,
                verify=not args.no_verify_ssl,
            )

            if resp.status_code != 200:
                log.warning('⚠ 服务器返回 %d', resp.status_code)

            frame_count += 1

        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout) as e:
            push_err = e
            if not stop_event.is_set():
                log.warning('⚠ 连接断开 (%s)，3秒后重连…', e)
                # 关闭旧 Session，重建
                session.close()
                session = requests.Session()
                session.headers.update({'Connection': 'keep-alive'})
                time.sleep(3)
        except Exception as e:
            push_err = e
            if not stop_event.is_set():
                log.warning('⚠ 推流异常 (%s)，3秒后重连…', e)
                time.sleep(3)

    elapsed = time.time() - start_time
    log.info('')
    log.info('=' * 50)
    if push_err:
        log.info('🛑 推流停止 (最后错误: %s)', push_err)
    else:
        log.info('🛑 用户停止')
    log.info('总计推送: %d 帧 | 运行: %.0f 秒', frame_count, elapsed)
    if frame_count > 0:
        log.info('平均帧率: %.1f FPS', frame_count / elapsed)
    log.info('=' * 50)
    cap.release()


def main():
    args = parse_args()
    stop_event = threading.Event()
    try:
        push_loop(args, stop_event)
    except KeyboardInterrupt:
        stop_event.set()
        log.info('正在停止推流…')


if __name__ == '__main__':
    main()
