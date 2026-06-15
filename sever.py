import sys
import signal
import asyncio
import threading

import dashscope
import pyaudio
import websockets
from dashscope.audio.asr import *


mic = None
stream = None
recognition = None

sample_rate = 16000
channels = 1
dtype = 'int16'
format_pcm = 'pcm'
block_size = 3200

connected_clients = set()
main_loop = None


async def websocket_handler(websocket):
    connected_clients.add(websocket)
    print("网页已连接")

    try:
        await websocket.wait_closed()
    finally:
        connected_clients.discard(websocket)
        print("网页已断开")


async def notify_browser(message):
    if connected_clients:
        await asyncio.gather(
            *(client.send(message) for client in connected_clients),
            return_exceptions=True
        )


def send_to_browser(message):
    if main_loop:
        asyncio.run_coroutine_threadsafe(notify_browser(message), main_loop)


class Callback(RecognitionCallback):
    def on_open(self) -> None:
        global mic
        global stream

        print('RecognitionCallback open.')

        mic = pyaudio.PyAudio()
        stream = mic.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=sample_rate,
            input=True
        )

    def on_close(self) -> None:
        global mic
        global stream

        print('RecognitionCallback close.')

        if stream:
            stream.stop_stream()
            stream.close()

        if mic:
            mic.terminate()

        stream = None
        mic = None

    def on_complete(self) -> None:
        print('RecognitionCallback completed.')

    def on_error(self, message) -> None:
        print('RecognitionCallback task_id:', message.request_id)
        print('RecognitionCallback error:', message.message)

        if stream:
            stream.stop_stream()
            stream.close()

        sys.exit(1)

    def on_event(self, result: RecognitionResult) -> None:
        sentence = result.get_sentence()
        if 'text' in sentence:
            text = sentence['text']
            print('识别到:', text)

            if text:
                if '咪咪咪咪' in text:
                    print('检测到：咪咪咪咪 -> 特殊出场')
                    send_to_browser('special:mimimimimi')

                elif any(word in text for word in ['咪咪', '秘密', '你你', '妮妮', '嗯']):
                    print('检测到：咪咪/秘密/你你/妮妮/嗯 -> 通知跳转')
                    send_to_browser('next')

                elif '尼奥' in text or '你好' in text:
                    print('检测到：你好/尼奥 -> 放松')
                    send_to_browser('action:fangsong')

                elif any(word in text for word in ['哦嗷嗷', '喔嗷嗷', '呜嗷嗷', '嗷嗷', 'うわわ', '女娃娃', '我挖挖', '你汪汪', '往往', '哇娃娃', '哇哇哇', '不哦哦', '你挖挖', '娃娃', '528', '午安', '五啊', '我不好啊']):
                    print('检测到打架动作关键词 -> 打架')
                    send_to_browser('action:dajia')

                elif any(word in text for word in ['咪嗷喔', '木马', '贴贴', '不啊', '我马', '罗马', '我妈', '母马', '木啊']):
                    print('检测到无语动作关键词 -> 无语')
                    send_to_browser('action:wuyu')

                elif '哈哈' in text:
                    print('检测到：哈哈 -> 害怕')
                    send_to_browser('action:haipa')

            if RecognitionResult.is_sentence_end(sentence):
                print('句结束: %s' % sentence['text'])


def signal_handler(sig, frame):
    global recognition

    print('Ctrl+C pressed, stop recognition ...')

    if recognition:
        recognition.stop()

        print('Recognition stopped.')
        print(
            '[Metric] requestId: {}, first package delay ms: {}, last package delay ms: {}'
            .format(
                recognition.get_last_request_id(),
                recognition.get_first_package_delay(),
                recognition.get_last_package_delay(),
            )
        )

    sys.exit(0)


def start_recognition():
    global recognition

    dashscope.api_key = "sk-5ac472dea88745739a750942dd0ae5ce"
    dashscope.base_websocket_api_url = 'wss://dashscope.aliyuncs.com/api-ws/v1/inference'

    callback = Callback()

    recognition = Recognition(
        model='fun-asr-realtime',
        format=format_pcm,
        sample_rate=sample_rate,
        semantic_punctuation_enabled=False,
        callback=callback
    )

    recognition.start()

    print("语音识别已启动，说“咪咪”跳转页面。按 Ctrl+C 停止。")

    while True:
        if stream:
            data = stream.read(block_size, exception_on_overflow=False)
            recognition.send_audio_frame(data)


async def main():
    global main_loop

    main_loop = asyncio.get_running_loop()

    server = await websockets.serve(websocket_handler, "localhost", 8765)
    print("WebSocket 服务已启动：ws://localhost:8765")

    recognition_thread = threading.Thread(target=start_recognition, daemon=True)
    recognition_thread.start()

    await server.wait_closed()


if __name__ == '__main__':
    signal.signal(signal.SIGINT, signal_handler)
    asyncio.run(main())
