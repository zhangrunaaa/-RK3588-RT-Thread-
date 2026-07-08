#!/usr/bin/env python3
"""
Orbbec Astra Pro 相机帧上传工具
- 通过 OpenCV 直接读取 RGB 帧（UVC 接口）
- JPEG 编码后通过 HTTPS POST 上传到公网服务器
- 默认 1 FPS，可配置

用法:
  python3 camera_upload.py                                     # 默认参数
  python3 camera_upload.py --url https://your-domain/upload    # 自定义地址
  python3 camera_upload.py --fps 2 --width 320 --height 240   # 低分辨率高帧率
"""

import cv2
import requests
import time
import argparse
import logging
import sys

# ── 日志 ──
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger('camera_upload')


def parse_args():
    parser = argparse.ArgumentParser(description='Orbbec 相机帧上传工具')
    parser.add_argument(
        '--url', type=str,
        default='https://www.xinxun.online/upload',
        help='服务器上传 URL (默认: https://www.xinxun.online/upload)'
    )
    parser.add_argument(
        '--device', type=int, default=0,
        help='OpenCV 摄像头设备号 (默认: 0)'
    )
    parser.add_argument(
        '--fps', type=float, default=1.0,
        help='上传帧率 (默认: 1 FPS)'
    )
    parser.add_argument(
        '--width', type=int, default=640,
        help='采集宽度 (默认: 640)'
    )
    parser.add_argument(
        '--height', type=int, default=480,
        help='采集高度 (默认: 480)'
    )
    parser.add_argument(
        '--jpeg-quality', type=int, default=80, choices=range(1, 101), metavar='[1-100]',
        help='JPEG 压缩质量 (默认: 80)'
    )
    parser.add_argument(
        '--verify-ssl', action='store_true',
        help='验证 SSL 证书 (默认不验证，因为自签名/面板证书)'
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── 打开摄像头 ──
    log.info('正在打开摄像头 /dev/video%d ...', args.device)
    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        log.error('❌ 无法打开摄像头! 请检查设备连接')
        sys.exit(1)

    # 尝试设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    # 读取一帧确认
    ret, frame = cap.read()
    if not ret:
        log.error('❌ 无法读取视频帧!')
        cap.release()
        sys.exit(1)

    actual_h, actual_w = frame.shape[:2]
    log.info('✅ 相机已连接，实际分辨率: %d × %d', actual_w, actual_h)

    # ── SSL ──
    verify_ssl = args.verify_ssl
    if not verify_ssl:
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        log.info('⚠ SSL 证书验证已禁用')

    # ── 状态变量 ──
    interval = 1.0 / args.fps
    last_upload = 0.0
    frame_count = 0
    fail_count = 0
    start_time = time.time()

    log.info('=' * 50)
    log.info('开始上传 → %s', args.url)
    log.info('帧率: %.1f FPS | JPEG质量: %d | 分辨率: %d×%d',
             args.fps, args.jpeg_quality, actual_w, actual_h)
    log.info('按 Ctrl+C 停止')
    log.info('=' * 50)

    try:
        while True:
            # ── 读取帧 ──
            ret, frame = cap.read()
            if not ret:
                log.warning('⚠ 读取帧失败，等待重试...')
                time.sleep(0.1)
                continue

            # ── 速率限制 ──
            now = time.time()
            if now - last_upload < interval:
                time.sleep(0.005)
                continue

            last_upload = now

            # ── JPEG 编码 ──
            ret, jpeg_buf = cv2.imencode(
                '.jpg', frame,
                [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality]
            )
            if not ret:
                log.warning('⚠ JPEG 编码失败')
                continue

            jpeg_bytes = jpeg_buf.tobytes()

            # ── HTTP 上传 ──
            try:
                resp = requests.post(
                    args.url,
                    data=jpeg_bytes,
                    headers={'Content-Type': 'image/jpeg'},
                    timeout=15,
                    verify=verify_ssl,
                )
                frame_count += 1

                if resp.status_code == 200:
                    # 每 60 帧或第一帧打印成功日志
                    if frame_count == 1 or frame_count % 60 == 0:
                        elapsed = time.time() - start_time
                        log.info('✅ 已上传 %d 帧 | 平均 %.1f FPS | 失败 %d 次',
                                 frame_count, frame_count / elapsed, fail_count)
                else:
                    log.warning('⚠ 服务器返回状态码 %d: %s',
                                resp.status_code, resp.text[:100])

            except requests.exceptions.ConnectionError:
                fail_count += 1
                if fail_count <= 3:
                    log.error('❌ 连接服务器失败 (第%d次): 检查网络/服务器是否运行', fail_count)
                time.sleep(2)

            except requests.exceptions.Timeout:
                fail_count += 1
                if fail_count <= 3:
                    log.error('❌ 上传超时 (第%d次)', fail_count)

            except requests.exceptions.RequestException as e:
                fail_count += 1
                if fail_count <= 3:
                    log.error('❌ 上传异常: %s', e)
                time.sleep(1)

            # 第一帧后切换到信息更简洁的模式（只输出错误）
            if frame_count == 3:
                log.info('已稳定运行，切换到静默模式（仅输出异常）')

    except KeyboardInterrupt:
        elapsed = time.time() - start_time
        log.info('')
        log.info('=' * 50)
        log.info('🛑 用户停止')
        log.info('总计上传: %d 帧 | 失败: %d 次 | 运行: %.0f 秒',
                 frame_count, fail_count, elapsed)
        if frame_count > 0:
            log.info('平均帧率: %.1f FPS', frame_count / elapsed)
        log.info('=' * 50)
    finally:
        cap.release()
        log.info('摄像头已释放')


if __name__ == '__main__':
    main()
