"""Pipeline processors that don't fit anywhere else.

Right now: ``TrailingSilenceProcessor`` — emits a short tail of PCM silence
after the bot finishes a turn so a downstream VAD reliably fires
end-of-speech.
"""

from __future__ import annotations

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    OutputAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class TrailingSilenceProcessor(FrameProcessor):
    """Pump PCM16 silence after every ``TTSStoppedFrame``.

    Pipecat's WebRTC transports (``SmallWebRTCTransport``, ``DailyTransport``)
    honor ``audio_out_auto_silence`` to keep audio flowing during gaps;
    ``FastAPIWebsocketTransport`` does not — it just stops sending bytes when
    the bot is done. That breaks the Veris ``voice_ws`` actor, whose VAD
    treats "no data" as ambiguous (could be network gap) and only fires
    speech-stopped after ~1500 ms of actual silence frames. So we synthesize
    that silence at the pipeline level for the WS path.

    We key off ``TTSStoppedFrame`` (emitted by the LLM/TTS service when its
    audio generation ends), not ``BotStoppedSpeakingFrame`` — the latter is
    emitted by the output transport, downstream of this processor, so we'd
    never see it.

    Mirrors the 1700 ms tail the original ``mini-bcs-voice`` agent pumps
    after each Realtime turn — 1500 ms VAD threshold + 200 ms safety.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 24000,
        num_channels: int = 1,
        silence_ms: int = 1700,
        chunk_ms: int = 20,
    ) -> None:
        super().__init__()
        self._sample_rate = sample_rate
        self._num_channels = num_channels
        self._silence_ms = silence_ms
        self._chunk_ms = chunk_ms

        samples_per_chunk = sample_rate * chunk_ms // 1000
        self._chunk_bytes = samples_per_chunk * 2 * num_channels  # PCM16
        self._n_chunks = silence_ms // chunk_ms

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)

        if (
            isinstance(frame, TTSStoppedFrame)
            and direction == FrameDirection.DOWNSTREAM
        ):
            logger.debug(
                f"[trailing-silence] flushing {self._silence_ms}ms after TTSStoppedFrame"
            )
            silence_bytes = b"\x00" * self._chunk_bytes
            for _ in range(self._n_chunks):
                await self.push_frame(
                    OutputAudioRawFrame(
                        audio=silence_bytes,
                        sample_rate=self._sample_rate,
                        num_channels=self._num_channels,
                    ),
                    direction,
                )
