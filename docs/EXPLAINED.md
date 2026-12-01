# Dynamic batching, explained

## The problem

Running a model has two kinds of cost:

- a **fixed cost** you pay every time you call the model, however many inputs you pass (launching the computation, Python overhead, moving weights through the CPU cache);
- a **per-item cost** for each input in the call.

If 32 people each call the model separately, you pay the fixed cost 32 times. If you call it once with all 32 inputs, you pay it once.

Our measurements: DistilBERT on CPU takes about 12 ms for 1 text but 109 ms for 32 texts. That is 3.4 ms per text instead of 12.

## The bus analogy

The model is a bus. Driving the route costs the same whether 1 or 32 passengers are on board (fixed cost), plus a little time per passenger to board (per-item cost).

- **No batching:** a taxi per passenger. When 32 people show up, 31 of them wait in line for the taxi to come back.
- **Dynamic batching:** a bus that leaves when it is full (`MAX_BATCH_SIZE`) or when the first passenger has waited `MAX_WAIT_MS`, whichever comes first.

## Why `MAX_WAIT_MS` matters

Without a timeout, a passenger alone at the stop would wait forever for the bus to fill. `MAX_WAIT_MS` puts a ceiling on how long batching delays you to find company. It is the knob between latency and throughput:

- larger: fuller buses, more throughput, but each request may wait longer;
- smaller: lower added latency, but smaller batches.

In this project the timer starts when the batcher picks up the first request of a batch. While the model is busy, waiting is unavoidable anyway, so `MAX_WAIT_MS` is the *extra* delay batching adds on top of that.

## The coat-check ticket (`asyncio.Future`)

32 requests go into one model call and 32 answers come out. How does each answer get back to the right person?

Each request handler creates a `Future` and puts `(input, future)` on the queue, then waits on the future. That future is a coat-check ticket. The batcher keeps the batch in order, so output number 7 belongs to the request that brought input number 7, and the batcher calls `future.set_result(output)` on ticket 7. Handler 7 wakes up holding exactly its own answer. Nobody searches for anything; the order of the list does the matching.

If the model crashes, the batcher puts the error on every ticket in the batch, so no caller hangs forever.

## Why the model runs in a thread

The model call blocks for tens of milliseconds. If it ran directly on the asyncio event loop, the server could not even accept new requests during that time, and the next batch could not start forming. `asyncio.to_thread` moves the blocking call to a worker thread, and the event loop keeps receiving requests and filling the queue.

## Why batching loses at low load

With one client there is nobody to share the bus with. The lone request waits up to `MAX_WAIT_MS` for passengers who never come, then rides alone. You paid the wait and got nothing for it. We measured +10 ms (mock) and +12 ms (DistilBERT) p95 at 1 client, which matches `MAX_WAIT_MS = 10`.

Under load the opposite happens: the baseline's line gets longer and longer (p95 grows linearly with clients), while batching serves the whole line in a few trips.

## Why the baseline uses a lock

The mock model is `time.sleep`. Sleeping threads do not compete for the CPU, so without a lock the baseline would "run" 30 models at once in 30 threads and look great. A real model on one CPU cannot do that. The lock makes the baseline run one model call at a time, same as the batcher, so the only difference between the two is sharing.

---

## Likely interview questions

**1. What is dynamic batching and why does it improve throughput?**
Grouping requests that arrive close together into one model call. Each call has a fixed cost, and batching pays it once per batch instead of once per request. Hardware also does more work per instruction on bigger inputs (vectorized matrix math). In this project, throughput went 3.9x higher on DistilBERT at 32 clients.

**2. How do you pick `MAX_BATCH_SIZE` and `MAX_WAIT_MS`?**
Batch size: measure model latency per batch size and stop where per-item cost stops dropping or memory runs out. Wait: start from your latency budget. If the SLO is p95 < 100 ms and the model takes 60 ms at the target batch size, you can afford at most about 40 ms of waiting, minus margin. Then load-test, like this project does.

**3. How does each caller get the right result back?**
Each request carries an `asyncio.Future`. The batcher keeps inputs and futures in the same order, runs the model, and sets output *i* on future *i*. The test `test_results_routed_to_right_caller` sends 200 requests with jitter and checks each one gets its own echo.

**4. Why is batching slower at low load?**
A lone request waits up to `MAX_WAIT_MS` for company that never arrives. Fix ideas: adaptive wait (skip waiting when the queue has been empty), or flush immediately when the model is idle.

**5. Why not just run more threads or processes for the baseline?**
On one CPU or one GPU, parallel copies compete for the same compute. You get little more throughput and more memory use. More replicas help only with more hardware, and each replica still benefits from batching.

**6. What happens if the model raises an exception?**
The batcher catches it, sets the exception on every future in that batch (all those callers get an error), and keeps running for the next batch. Tested in `test_model_error_reaches_every_caller_and_batcher_survives`.

**7. What is the difference between p50, p95 and p99, and why report them?**
p95 is the latency that 95% of requests beat. The mean hides the slow tail that users notice; p95 and p99 show it. Our percentile uses linear interpolation between sorted samples, same as numpy's default.

**8. What is closed-loop vs open-loop load testing?**
Closed loop: N clients, each sends a new request only after the previous one returns (this project). Open loop: requests arrive at a fixed rate regardless of responses. Closed loop can hide overload because slow servers slow the clients down too. Open loop is closer to internet traffic.

**9. What was hard / what bugs did you find?**
Two, both found from the data. (a) A single shared httpx client capped the load generator around 190 req/s; one client per worker fixed it. (b) The batch size histogram showed batches alternating 31 and 1. The timeout counted from request arrival, so requests that waited during the previous batch were flushed alone. Starting the timer at pickup fixed it.

**10. How would this change for a GPU or for LLMs?**
On a GPU the fixed cost (kernel launches, memory transfers) is relatively larger, so batching helps even more. For LLMs, requests generate different numbers of tokens, so static batches waste slots waiting for the longest one. Systems like vLLM use continuous batching: requests join and leave the batch at every token step.

**11. Bonus: how would you scale this beyond one process?**
Run several replicas behind a load balancer, each with its own batcher. Keep batches per replica large enough by routing with something like least-outstanding-requests rather than round robin.
