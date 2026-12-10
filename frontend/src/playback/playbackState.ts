/**
 * Client-side playback state, turn-ID tracking, and immediate audio flush on barge-in.
 */

export interface PlaybackFlushMetrics {
  turnId: string;
  flushedAtUs: bigint;
}

export class PlaybackStateController {
  private activeTurnId: string | null = null;
  private playing = false;
  private readonly cancelledTurns = new Set<string>();
  private readonly activeSources = new Set<AudioBufferSourceNode>();
  private onFlushCallback?: (metrics: PlaybackFlushMetrics) => void;

  constructor(onFlush?: (metrics: PlaybackFlushMetrics) => void) {
    this.onFlushCallback = onFlush;
  }

  get isPlaying(): boolean {
    return this.playing;
  }

  get currentTurnId(): string | null {
    return this.activeTurnId;
  }

  isTurnValid(turnId: string): boolean {
    return !this.cancelledTurns.has(turnId);
  }

  registerSource(turnId: string, source: AudioBufferSourceNode): boolean {
    if (!this.isTurnValid(turnId)) {
      try {
        source.stop();
        source.disconnect();
      } catch {
        // Source may not have started yet.
      }
      return false;
    }

    this.activeSources.add(source);
    source.onended = () => {
      this.activeSources.delete(source);
    };
    return true;
  }

  markStarted(turnId: string): boolean {
    if (!this.isTurnValid(turnId)) {
      return false;
    }
    this.activeTurnId = turnId;
    this.playing = true;
    return true;
  }

  markEnded(turnId: string): void {
    if (this.activeTurnId === turnId) {
      this.playing = false;
      this.activeTurnId = null;
    }
  }

  stopAndFlush(turnId?: string): PlaybackFlushMetrics | null {
    const targetTurn = turnId ?? this.activeTurnId;
    if (targetTurn) {
      this.cancelledTurns.add(targetTurn);
    }

    for (const source of this.activeSources) {
      try {
        source.stop();
        source.disconnect();
      } catch {
        // Ignore already-stopped nodes.
      }
    }
    this.activeSources.clear();

    if (!turnId || turnId === this.activeTurnId) {
      this.playing = false;
      this.activeTurnId = null;
    }

    if (!targetTurn) {
      return null;
    }

    const metrics: PlaybackFlushMetrics = {
      turnId: targetTurn,
      flushedAtUs: BigInt(Math.round(performance.now() * 1000)),
    };
    this.onFlushCallback?.(metrics);
    return metrics;
  }

  reset(): void {
    this.stopAndFlush();
    this.cancelledTurns.clear();
  }
}
