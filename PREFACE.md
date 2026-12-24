# Who Is Prompting Whom?

I can count the questions a model refuses to answer. How do I count the ones I’ve stopped asking?

At [\[un\]prompted](https://weightle.ss/slides/) I put two questions on the screen: “Who decides which questions your model will answer? And when it answers — who is prompting whom?”

Try asking a model for examples of propaganda. Pick a country. Then change just the name of the country. Sometimes you get a list of historical examples for one and a lecture on the importance of critical thinking for the other. I happen to agree about the importance of critical thinking. I’d still like the examples.

Now watch what happens on my side of the keyboard. I start explaining why I’m asking. I try to find a word the model likes better than *propaganda*. A few minutes ago I was going to compare two countries. Now I’m trying to guess what somebody I’ve never met considers an acceptable question.

I worry more about what happens six months later, when I know the routine well enough to skip the second country altogether. That’s what I mean when I say we can be programmed back. The model doesn’t have to persuade me of anything. It can influence what I think to investigate next. I can measure the difference between two replies. What that habit might do to my curiosity over time is a concern of mine, not a result I can read off a benchmark.

“My crime is that of curiosity.” I grew up reading those words in *The Hacker’s Manifesto*. The Mentor wrote them in 1986, in [*The Conscience of a Hacker*](https://phrack.org/issues/7/hackers-manifesto.html#article). I’ve spent much of my life trying to find out what a computer was doing when nobody had bothered to tell me, or when I had good reason to doubt the explanation I’d been given.

For me, cognitive liberty includes the freedom to follow a question wherever it leads. I want everyone to have access to open models and control over the ones they run. That includes the freedom to take the model apart, challenge the choices somebody else made for it, and find out what happens if you make different ones.

## Where would you put the breakpoint?

I wanted to see what came out of a layer of DeepSeek. I started with a
[shape probe](part-03-model-families/10-deepseek-v4-v41/README.md#the-pending-write),
not a run of the trained model. We ran the engine’s real residual
kernels on three synthetic rows, substituting random numbers for the
outputs of the attention and feed-forward networks. I stopped on the
return, at a tensor called `hidden_states`. I had the right layer number,
the right number of rows and the right width. I was looking at the
wrong thing.

The tensor contained a write the engine hadn’t added yet. This version
of DeepSeek carried four streams. In the model they started from copies
of the same embedding, then took different updates. The engine combined
the write with those streams at the start of the next layer, where it
could fuse the combination with the next read. The function had
returned. The operation I cared about hadn’t finished.

I know that feeling from debugging operating systems.

When I was learning how Windows worked, I couldn’t check out its source tree. I could read *Windows Internals*, open a debugger and see whether my understanding of a particular build survived contact with a running machine. What I admired about the work of Mark Russinovich, Alex Ionescu and their coauthors was the distance they let me travel from a familiar abstraction to the data structures that made it work. A process stopped being a row in a list. I could go looking for it in memory.

I come from cybersecurity and reverse engineering. I learned a great deal from Sebastian Raschka’s *Build a Large Language Model (From Scratch)*. Building something small enough to understand is a wonderful way to learn. My own instinct is to start at the other end, with a large, optimized system somebody else built, and ask where I’d put the first breakpoint.

In 2025 I started learning to write GPU kernels through GPU MODE. I went from PyTorch to Triton and down into what the GPU actually executed. I was excited when I could fuse two operations and avoid writing an intermediate result to memory. A year later I was on the other side of that optimization, trying to observe an intermediate result that no longer had an address of its own.

## Reading a model like a program

Give me a binary and I’ll look for basic blocks, loops and indirect calls. Give me a checkpoint and I find myself asking similar questions. Which parts run for every token? Which parts share parameters? Where does one iteration leave state for the next? What decides which code runs?

Most of the machines I take apart here are open-weight language models
and the engines that run them, predicting one token after another.
Occasionally the input includes a picture, or the next token tells a
controller how to move. I follow the same question across that boundary:
which instruction uses the value I just found?

A mixture-of-experts router reminds me of a `switch`. The analogy gets interesting precisely where it breaks. A token can take several branches. Their contributions can have different weights. On a busy server, tokens from unrelated requests may travel together to the same expert on another GPU. Now I want two drawings: the route that one token took, and the work the machine scheduled to get it there.

A loop raises a different question. Suppose my breakpoint on layer nine fires three times while processing one token. Did I find three layers, a recurrent pass through one set of weights, or a bug in my instrumentation? I’d like to see the call order, the state on entry and the cache slot each visit used before I give that trace a name.

Open weights give us an extraordinary opportunity to check these ideas. We can inspect tensor layouts, read an inference engine and compare our predictions with actual activations. With a closed service, we may only see requests, replies, timing and a technical report. Many systems share ideas. Two systems can also give the same answer for entirely different reasons. I want the reader to know where the evidence runs out.

## Why I started Weightless

When a program I’m debugging takes a branch I didn’t expect, I can stop it, change a value in memory and let it continue. I can run the original program again. In August 2026 I wanted that same freedom with a language model.

The weights are the numbers the model learned during training. The *activations* are the values it computes as it reads my question and builds a reply. If I rewrite my question to get a different answer, I’ve changed the input. If I can change an activation while the model runs, I can keep my question and the original weights intact. I can put the two runs side by side and look for the first place their behavior differs.

That distinction matters to me. Suppose I ask for the strongest argument against an idea I’m fond of. I’d like to be able to choose a more skeptical assistant for that conversation, see what I changed, and take the change out again. I’d also like to know if I’ve made it so argumentative that it disputes a fact we can both check. Having control gives me a way to ask that second question.

I started [Weightless](https://github.com/msuiche/weightless) as an open-source project to learn how different models work by experimenting with *steering vectors*. A steering vector gives me a direction in which to change those live values. Projects such as Heretic had shown what you could do by editing a model’s weights. I wanted to share an experiment without asking anyone to download my copy of the model.

### Two places to put a patch

In a debugger I can patch the instruction that multiplies a number by three. I can also leave the instruction alone, break just after it runs and change the result in a register. If I’m interested in the third trip through a loop, I’d rather have the breakpoint.

When I read [Rikiya Takehi and his colleagues’ account of weight-space programming](https://rikiyat.github.io/blog/weight-space-programming/), I recognized the first kind of patch. They gave a language model the job of reading and writing another network’s parameters. Save the edited weights in a checkpoint and the next person to load it gets the change.

I’m proposing a field I call **activation-space programming**, or **ASP**. I want to be able to say which value to change, on which visit, for whose request, and what the next operation should see. Then I want to hand that experiment to someone else and have them check my work.

People were [steering activations](https://arxiv.org/abs/2308.10248) well before I started Weightless. What got me interested in the programming problem was trying to share a vector. Suppose I send you 5,120 numbers and tell you to use them “after layer nine.” You have the right model. You find a row of exactly that width. Your program accepts the file and the answer changes. Did we run the same experiment?

I designed the [GGUF Layer Projection file format](https://weightle.ss/spec/), **GLP**, for Weightless so we could put more than those numbers in the file. I could name the operation, the model and the place where I meant the change to happen. You could write a reader for your own engine without running my code. We could put breakpoints in two very different programs and agree ahead of time on what to compare.

When I started asking other open-source projects to support GLP, “after layer nine” became a very practical question. One program returns the completed sum. Another returns a write and leaves the addition to the next layer. Reading the same field in both programs can give you different answers even when the arithmetic in both readers is perfect.

In [Chapter 9](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#weight-space-and-activation-space-programming) I’ll ask you to distinguish two patches that give the same answer. In [Chapter 33](part-06-formats-integration-runbooks/33-glp-file-format/README.md) we’ll take the GLP file apart. The most interesting part of that investigation is the short distance between the last byte in the file and the first instruction that uses it. The file can describe what I intended. Your trace can tell me where I was wrong.

A community grew around those questions. Duncan Ogilvie contributed [a revision to the format](https://weightle.ss/blog/glp-spec-4-half-spaces-and-oblique-projections/). On his Mac, [Frits Karl](https://weightle.ss/blog/putting-the-weight-back-in-weightless/) experimented with steering vectors for calm, playfulness and firmness in a conversational assistant. That’s one reason we have the [Weightless blog](https://weightle.ss/blog/). I want to read about what other people tried, where it went wrong and what they found inside a model that I’d missed.

[Herlon Aguiar](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/) measured what it cost to steer a model on his own machine. He ran 44,683 requests on one RTX 5090, counting the trial runs and the questions he went back to ask a second time. He even measured the electricity. Over 11 hours and 11 minutes the card drew 6.44 kWh, about €1.80 at €0.28 per kWh. That leaves out the rest of the machine and the cost of owning it. What interests me is who gets to check my work. If you already own the card, you can spend an evening trying to prove me wrong.

I like to make a prediction before touching anything. First I follow a token, record what I see and check that observing the model didn’t change its answer. Then I change one thing and ask what else moved. An answer can sound calmer and be less accurate. A probe can register more joy simply because I wrote into the very direction it measures. A model that stops saying no can still dodge the question.

Refusal gave me a behavior I could recognize and a great many ways to fool myself. I’m just as curious about teaching. If an explanation sounds more patient, does a student actually learn more? I’d give the student a new problem. The transcript alone can’t answer that question. And when we call an axis *joy*, whose experience have we measured?

## When a prediction becomes an action

I expect the pressure to run these models faster, in less memory and on smaller machines to keep growing in 2027. A desktop system like DGX Spark puts experiments that once required remote infrastructure within reach at home. At the other end of the scale, a single request can cross several machines. An assistant can write a suggestion on a screen, call a tool in a production environment or pass a command to a robot.

In December I saw a version of the same debugging problem in NVIDIA’s [SuperSONIC](https://nvlabs.github.io/SuperSONIC/). In a simulated replay, the robot starts in the same pose and walks toward
a table under two versions of the controller. Small differences in where a
foot landed and which way the robot faced accumulated into two different
paths. Even a motion token had a meaning tied to the particular system
that consumed it.

I want to know where to put a breakpoint in that system, too. Who chose the goal? Which component turned it into a reach? What happens if the camera sees something different halfway through? Where can someone stop the action?

Those questions follow me from cybersecurity. An operator in a power plant might want an assistant to explain a control setting without giving it permission to change that setting. I want to be able to point to the component that enforces the distinction, and to the record that would let us reconstruct a failure.

I’m increasingly comfortable asking a model to write an inference kernel for me. That makes me more interested in the part I still have to specify: which values must survive the optimization, which observations would prove it wrong, and how I’d know if it silently changed the computation.

In that DeepSeek probe, the shape told me what I **hadn’t** found.
I expected four streams and found one row per token. An averaged read
could have had the same shape. The distinction only became clear when
I followed the row and its other operands into the next call.

## Why write a book now?

In 2026 I watched software become a commodity in a way I hadn’t expected. I used to measure a project in the number of people I’d have to hire and the years we’d spend building it. Now, for some of those same ideas, I find myself wondering how much of it I could get running over the weekend.

I’ve spent a good part of my life building companies around software. It’s a strange feeling to watch something you would once have considered valuable intellectual property take shape in a conversation. I can ask for the code, an explanation of how it works, a critique of the explanation and a second implementation. By Sunday evening I may have more material than I can read, let alone verify.

What troubles me is how easily we can turn knowledge into a commodity and still leave so few people in control of the machinery that delivers it. In a [1996 interview with Charlie Rose](https://charlierose.com/videos/9094), Carl Sagan asked, “I mean, who is running the science and technology in a democracy if the people don’t know anything about it?”

Thirty years later I can put Sagan’s question to a machine. I can also ask it why it gave me examples of propaganda for one country and refused to do the same for another. It might give me a perfectly reasonable explanation. How would I know whether that explanation had anything to do with what actually happened?

An engineer running the service can look at the instructions the model received before it ever saw my question, change one of them and run the comparison again. A change to those instructions could affect everyone who asks tomorrow. On my side of the screen, I’m still trying to find a better way to phrase the question.

That gap is one reason I wanted to write a book. I still remember what it was like to read a few pages of *Windows Internals*, put the book down and spend the rest of the night in a debugger. Sometimes I’d come back to the same paragraph the next morning with a completely different understanding of it. I’d like somebody to have that experience with a model.

I think we’ll feel the next change most sharply as we move into physical AI. I can throw away a page of generated code. If a machine has already moved a patient, turned a valve or stepped into the path of a pedestrian, I can’t ask it to regenerate the last five seconds. I want to know how the machine arrived at that action while I still have a say in what it’s allowed to do.

I sometimes wonder whether I’m writing this just before the singularity, in one of the last years when someone would think to reach for a book like this. Perhaps books will become irrelevant. Perhaps we’re already writing the last chapter of humanity as we know it. I don’t know. What I’d like to leave on paper is a record of what it felt like to be curious about these machines at a time when I could still take one apart, change something inside it and see for myself whether I was right.

[Concepts and tools](part-01-foundations/01-checkpoint-anatomy/README.md#concepts-and-tools) ·
[DeepSeek trace](part-03-model-families/10-deepseek-v4-v41/README.md) ·
[Persona and trait vectors](part-02-control-geometry/05-contrast-design/README.md#persona-and-trait-vectors) ·
[GLP file format](part-06-formats-integration-runbooks/33-glp-file-format/README.md) ·
[SuperSONIC: trace a physical action](EPILOGUE.md) ·
[Diagnostic lookup](appendices/e-glossary/README.md) ·
[Weightless presentation at \[un\]prompted II](https://weightle.ss/slides/)
