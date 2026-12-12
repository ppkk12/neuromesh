interface ImportMetaEnv {
  readonly VITE_SIGNALING_URL?: string;
  readonly VITE_ICE_SERVERS?: string;
  readonly VITE_ICE_DEFAULT_STUN?: string;
  readonly VITE_TURN_URL?: string;
  readonly VITE_TURN_USERNAME?: string;
  readonly VITE_TURN_CREDENTIAL?: string;
  readonly VITE_TURN_CREDENTIALS_URL?: string;
  readonly VITE_MODEL_SMALL_URL?: string;
  readonly VITE_MODEL_QWEN4_URL?: string;
  readonly VITE_MODEL_QWEN38_URL?: string;
  readonly VITE_MODEL_NANBEIGE_URL?: string;
}
interface ImportMeta {
  readonly env: ImportMetaEnv;
}
