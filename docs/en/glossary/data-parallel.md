---
term: 'Data parallelism'
short: 'The batch is cut into parts, gradients are computed simultaneously and averaged.'
---

## In plain words

To train a model faster, you can split the work. We take a pack of examples, cut it into several parts and hand them to different workers. Each has its own copy of the model, works out how to adjust the numbers on its own part, and then everyone shares results and takes the average.

After that all copies receive the same adjustment and stay identical. As a result we have processed the pack of examples in less time.

## A real-life example

It is like three teachers marking a pile of tests: each takes their own part of the pile, then together they sum up the results. They can finish about three times faster than if one marked everything.

## Technically

The gradient of a batch is the average of the gradients of its parts, so the result equals single-threaded training. Large models are trained the same way: each GPU gets its part and gradients are averaged (all-reduce). We use CPU threads instead of GPUs.

## In science and AI more broadly

The "divide and conquer" idea is older than computers, and in computing parallel processing of data has developed over decades: from supercomputers for weather forecasting to modern graphics cards. One of the simplest approaches: each worker gets its own part of the data and the same program.

For neural networks this became the main way of training on several devices. Each one computes corrections on its slice of data, then the results are averaged and everyone gets the same update. This is how large models are trained on hundreds or thousands of graphics cards.

The catch is data exchange: averaging requires communication between devices, and with a very large number of participants it becomes the bottleneck. That is why for the biggest models this method is combined with other ways of splitting the work.
