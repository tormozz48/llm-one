import type { Checkpoint } from './Checkpoint.js';

export interface CheckpointRepository {
  save(checkpoint: Checkpoint): Promise<void>;
  /** The saved checkpoint, or undefined when there is none. */
  load(): Promise<Checkpoint | undefined>;
}
