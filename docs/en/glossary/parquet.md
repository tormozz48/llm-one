---
term: 'Parquet'
short: 'A columnar file format; the text column can be read on its own.'
---

## In plain words

Parquet is a file format for big tables. A table is usually stored row by row, whereas Parquet stores each column separately. If you need just one column, for example the text of articles, you do not have to read the rest.

This saves time and memory, and the files also come out more compact. For big datasets that live online and are downloaded in portions it is very convenient.

## A real-life example

A library card catalogue: if you only need authors' surnames, it is handier to have a separate drawer of surnames than to leaf through full cards with address, year and genre.

## Technically

We take Wikipedia from a parquet shard of the wikimedia/wikipedia dataset and read it with hyparquet in chunks of 2000 rows so as not to hold 660M characters in memory.

## In science and AI more broadly

Columnar formats came from the world of databases and analytics. Imagine a table with millions of rows and dozens of columns. An ordinary file stores data row by row, so reading a single column means scanning everything. A columnar format stores the values of each column together, so the column you need can be read on its own and quickly.

There is a pleasant side effect too: values within one column resemble each other, so they compress well. Parquet is one of the most widespread open formats of this kind. It grew out of big-data processing ecosystems and is now supported by a great many tools.

In AI, parquet has become a usual way to distribute large datasets: on public dataset hubs, texts, tables and labels are often stored in it. A common misconception is that it is a special format for AI. It is not: it is an ordinary engineering tool for large tables that happened to suit training data well.
