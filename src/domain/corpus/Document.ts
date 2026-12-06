/** One literary work: the unit the corpus is built from. */
export class Document {
  constructor(
    readonly id: string,
    readonly author: string,
    readonly text: string,
  ) {}

  withText(text: string): Document {
    return new Document(this.id, this.author, text);
  }
}
