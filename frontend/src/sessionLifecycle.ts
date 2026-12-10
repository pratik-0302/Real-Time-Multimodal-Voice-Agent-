/**
 * Resilient session startup with automatic rollback on partial failure
 * and fault-isolated shutdown cleanup.
 */

export interface ActiveSessionResources {
  sessionId: string;
  stopAudioCapture: () => Promise<void>;
  stopVideoCapture: () => void;
  closeAudioSocket: () => void;
  closeVideoSocket: () => void;
  deleteSession: () => Promise<void>;
}

export async function safeCleanupResources(
  resources: Partial<ActiveSessionResources>
): Promise<string[]> {
  const errors: string[] = [];

  const runSync = (label: string, fn?: () => void) => {
    if (!fn) return;
    try {
      fn();
    } catch (err) {
      errors.push(`${label}: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const runAsync = async (label: string, fn?: () => Promise<void>) => {
    if (!fn) return;
    try {
      await fn();
    } catch (err) {
      errors.push(`${label}: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  await runAsync("audioCapture", resources.stopAudioCapture);
  runSync("videoCapture", resources.stopVideoCapture);
  runSync("audioSocket", resources.closeAudioSocket);
  runSync("videoSocket", resources.closeVideoSocket);
  await runAsync("deleteSession", resources.deleteSession);

  return errors;
}

export function classifyStartupError(err: unknown): string {
  if (err instanceof DOMException) {
    if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
      return `Permission denied (${err.message || "microphone or camera access rejected"})`;
    }
    if (err.name === "NotFoundError") {
      return `Media device not found (${err.message || "no microphone or camera"})`;
    }
  }
  if (err instanceof Error) {
    return err.message;
  }
  return String(err);
}
