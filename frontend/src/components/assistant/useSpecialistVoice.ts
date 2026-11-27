"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { assistantApi, triggerAndroidHaptic } from "@/lib/assistantApi";

interface WebSpeechRecognitionInstance {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((ev: unknown) => void) | null;
  onerror: ((ev: { error?: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

function getSpeechRecognitionCtor(): (new () => WebSpeechRecognitionInstance) | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as {
    SpeechRecognition?: new () => WebSpeechRecognitionInstance;
    webkitSpeechRecognition?: new () => WebSpeechRecognitionInstance;
  };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null;
}

export function useSpecialistVoice({
  onFinalTranscript,
  onVoiceError,
}: {
  onFinalTranscript: (text: string, autoSubmit: boolean) => void;
  onVoiceError?: (msgTr: string) => void;
}) {
  const [listening, setListening] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [interimText, setInterimText] = useState("");
  const [ttsEnabled, setTtsEnabled] = useState<boolean>(false);

  const recognitionRef = useRef<WebSpeechRecognitionInstance | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const streamRef = useRef<MediaStream | null>(null);

  useEffect(() => {
    if (typeof window === "undefined") return;
    try {
      const saved = window.localStorage.getItem("qe_specialist_tts");
      if (saved === "1") setTtsEnabled(true);
    } catch {
      // ignore
    }
  }, []);

  const toggleTts = useCallback(() => {
    setTtsEnabled((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem("qe_specialist_tts", next ? "1" : "0");
        if (!next && typeof window !== "undefined" && "speechSynthesis" in window) {
          window.speechSynthesis.cancel();
        }
      } catch {
        // ignore
      }
      return next;
    });
  }, []);

  const speakTurkish = useCallback(
    (text: string) => {
      if (!ttsEnabled || typeof window === "undefined" || !("speechSynthesis" in window) || !text.trim()) {
        return;
      }
      try {
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance(text.replace(/[#*_`✅↩️↪️🔍⭐🧠📍]/g, "").trim());
        utter.lang = "tr-TR";
        utter.rate = 1.04;
        const voices = window.speechSynthesis.getVoices();
        const trVoice = voices.find((v) => v.lang?.toLowerCase().startsWith("tr"));
        if (trVoice) utter.voice = trVoice;
        window.speechSynthesis.speak(utter);
      } catch {
        // ignore TTS errors
      }
    },
    [ttsEnabled]
  );

  const stopMediaStream = useCallback(() => {
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
  }, []);

  const startCloudAudioFallback = useCallback(async () => {
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      onVoiceError?.("Bu cihazda mikrofon erişimi desteklenmiyor.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      chunksRef.current = [];
      const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : MediaRecorder.isTypeSupported("audio/mp4")
          ? "audio/mp4"
          : "";
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunksRef.current.push(ev.data);
      };

      recorder.onstop = async () => {
        setListening(false);
        stopMediaStream();
        const blob = new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" });
        if (blob.size < 32) return;
        setTranscribing(true);
        setInterimText("Ses bulutta çözümleniyor...");
        try {
          const base64 = await new Promise<string>((resolve, reject) => {
            const reader = new FileReader();
            reader.onloadend = () => resolve(String(reader.result || ""));
            reader.onerror = () => reject(new Error("Read failed"));
            reader.readAsDataURL(blob);
          });
          const res = await assistantApi.transcribeAudio(base64, blob.type || "audio/webm", "tr");
          setInterimText("");
          if (res.ok && res.text.trim()) {
            onFinalTranscript(res.text.trim(), true);
          } else {
            onVoiceError?.(res.message_tr || "Ses metne çevrilemedi.");
          }
        } catch {
          setInterimText("");
          onVoiceError?.("Ses çözümleme servisine ulaşılamadı.");
        } finally {
          setTranscribing(false);
        }
      };

      recorder.start();
      setListening(true);
      setInterimText("Dinleniyor (konuşmayı bitirince tekrar dokunun)...");
      triggerAndroidHaptic("voice");
    } catch {
      stopMediaStream();
      setListening(false);
      onVoiceError?.("Mikrofon izni verilmedi veya mikrofon kullanılamıyor.");
    }
  }, [onFinalTranscript, onVoiceError, stopMediaStream]);

  const stopListening = useCallback(() => {
    if (recognitionRef.current) {
      try {
        recognitionRef.current.stop();
      } catch {
        // ignore
      }
      recognitionRef.current = null;
    }
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      try {
        mediaRecorderRef.current.stop();
      } catch {
        // ignore
      }
      mediaRecorderRef.current = null;
      return;
    }
    stopMediaStream();
    setListening(false);
    setInterimText("");
  }, [stopMediaStream]);

  const toggleListening = useCallback(() => {
    if (listening) {
      stopListening();
      return;
    }

    const SpeechCtor = getSpeechRecognitionCtor();
    if (!SpeechCtor) {
      void startCloudAudioFallback();
      return;
    }

    try {
      const rec = new SpeechCtor();
      rec.lang = "tr-TR";
      rec.continuous = false;
      rec.interimResults = true;
      let capturedFinal = "";

      rec.onresult = (rawEv: unknown) => {
        const ev = rawEv as {
          results: ArrayLike<{ isFinal: boolean; 0: { transcript: string } }>;
        };
        let interim = "";
        let finalChunk = "";
        for (let i = 0; i < ev.results.length; i += 1) {
          const item = ev.results[i];
          const tr = item?.[0]?.transcript || "";
          if (item.isFinal) {
            finalChunk += tr + " ";
          } else {
            interim += tr;
          }
        }
        if (finalChunk.trim()) {
          capturedFinal = (capturedFinal + " " + finalChunk).trim();
        }
        setInterimText((capturedFinal + " " + interim).trim());
      };

      rec.onerror = (ev) => {
        recognitionRef.current = null;
        setListening(false);
        setInterimText("");
        if (ev?.error === "not-allowed") {
          onVoiceError?.("Tarayıcı mikrofon izni engellendi.");
        } else if (ev?.error === "network" || ev?.error === "service-not-allowed") {
          void startCloudAudioFallback();
        }
      };

      rec.onend = () => {
        recognitionRef.current = null;
        setListening(false);
        const done = capturedFinal.trim();
        setInterimText("");
        if (done) {
          onFinalTranscript(done, true);
        }
      };

      recognitionRef.current = rec;
      rec.start();
      setListening(true);
      setInterimText("Dinleniyor (Türkçe konuşun)...");
      triggerAndroidHaptic("voice");
    } catch {
      void startCloudAudioFallback();
    }
  }, [listening, onFinalTranscript, onVoiceError, startCloudAudioFallback, stopListening]);

  useEffect(() => {
    return () => {
      stopListening();
    };
  }, [stopListening]);

  return {
    listening,
    transcribing,
    interimText,
    ttsEnabled,
    toggleTts,
    toggleListening,
    stopListening,
    speakTurkish,
  };
}
