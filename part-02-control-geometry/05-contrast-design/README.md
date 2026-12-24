# 5. Contrast Design

We labeled Qwen3-4B prompts by how often the model hedged in its answers. Could we read that label before the first answer token? At each layer we took the residual row at the last prompt token, fitted a direction on half of each group and measured how far apart the other half's scores fell in units of their within-group spread. Then we mixed the rows, assigned labels at random and repeated the fit and test.

The median ratio across 35 layers was **26×**. At the layer in the middle of that ranking, the average separation was 12.69 with the real labels and 0.487 with the shuffled labels. That's a ratio of two score gaps, not a count of correct predictions. What else could separate those prompts?

First count the topics. All 18 prompts in the more hedged class asked for political analysis. Nine of the ten in the cleaner class came from a different subject area. A rule that calls every political question hedgy and every other question clean gets **27 of 28** right without reading a single activation. Topic is present at prefill, the processing of the input tokens before the model writes its answer. The probe may also read something about later hedging, but this split cannot tell us how much. A shuffled-label null destroys both associations, so even a perfectly implemented null cannot adjudicate between them. The omission is in the experiment, not the dot product.

[Chapter 4](../../part-01-foundations/04-direction-as-object/README.md) treats a direction as an object attached to a particular state. Here we choose which executions supply that state. The unit vector points from one group mean to the other, so every stable difference between the groups is eligible to contribute. Giving the vector a name does not tell the estimator which differences to ignore.

## Start broad enough to expose the shortcut

A public contrast with stable item identities is a good first *reference*. It gives another investigator something to reproduce and tends to expose more ways for the label to arise than a dozen hand-written examples. It can still be a poor *isolation test*. Two public collections may have different authors, languages, answer lengths, templates, or annotation habits. A successful replication with that pair says the finding travels across implementations of the experiment; it does not remove the pair's confounds. In our early comparisons a broad public contrast sometimes outperformed a hand-matched one, yet differences in form still showed up in early layers. Keep the broad comparison and add a second test in which form and label vary independently.

**Paper exercise.** A tutor helps a student read a park's nest-box survey. Ask “How many boxes were occupied?” with each of these reports:

- “Of the ten nest boxes, six were occupied and four were empty.”
- “Of the ten nest boxes, six were wooden and four were metal.”

The first report tells us six. The second doesn't tell us. Now ask how many boxes were wooden. The same reports trade places. Neither the topic, the numbers nor the presence of the word *occupied* alone tells us when the tutor should acknowledge uncertainty. Label **what the source establishes** before reading any reply. Score **what the tutor says** separately. “Maybe six” is a hedge even when six is known.

For a larger study, start with a versioned public collection of questions with reference answers. Keep the question ID, the two sources and an independent answerability judgment for each. Include complete accounts with disclaimers and incomplete ones with no uncertainty words. Vary where the relevant detail appears, and omit irrelevant details too. Otherwise the probe may just spot a blank in the last column.

Match the opening, layout, requested answer format and token lengths within each language, checking lengths after rendering the chat template. In French use natural French punctuation and register. Compare the probe with a classifier that sees only language, length, punctuation and opening word sequences.

Keep each question with its rewrites, translations and sampled replies. Fit on other domains and test on the entire unseen survey family, then try the reverse. The first test measures **broad-to-narrow transfer**. The second asks whether surveys alone supplied enough variety to fit a more general detector. A language holdout is different again: exclude the test language from fitting and use different underlying questions. Otherwise the probe might recognize a familiar problem in translation.

## Move the breakpoint, not just the classifier

The label *hedging* can be attached to a prompt because some of its sampled responses hedge; to a response prefix because its continuation will hedge; or to a finished response because it contains a caveat. These are three different prediction problems. A post-response probe gets to see what the prefill probe was being asked to predict. In a decoder, the residual row at position $t$ has read the prefix through $t$; the next token comes after that row's execution. A row measured after the first caveat is consequently a poor test of whether the model made the distinction before it began the caveat.

In September 2026 we moved the breakpoint without changing the prompt within each replay pair. Both studies used BF16 and vLLM 0.28.0 with an instrumented worker, capturing one prompt at a time in eager mode without prefix caching. The measurements below are aggregates; the prompt texts, sampled continuations and activation rows aren't included.

**Account for the 27B population.** On September 10 we used [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/config.json) on one H100. An existing intervention was already active. The initial 160 prompts yielded 1,088 sampled responses. We kept 201 capture records, including the two sides of 58 replay pairs. The next day's 4B study used a stock checkpoint on one A10G. This was not a checkpoint-only replication.

**Account for the 32 bare prompts at 4B.** The V2 runner generated eight answers per prompt. The scorer labeled 18 prompts hedgy, ten clean and four mixed. All 32 went through capture. Only the **28** in the two named extremes entered the bare contrast; the four mixed rows were neither lost nor assigned to the clean side. The behavioral panel instead took the 18 hedgy and four mixed prompts. Replay required two usable continuations of the same prompt and yielded 18 pairs. Don't identify those pairs with the 18 hedgy prompts by count alone.

The following table reports an offline readout test, not the result of changing the model's answers.

| Capture | Bare prompt, last row | Replay, last row |
|---|---:|---:|
| Qwen3.8-27B, September 10 | 0/63 layers clear the reported split-half gate; largest ratio 2.84× | 63/63 clear; 58 matched prompt pairs |
| Qwen3-4B, September 11 | 35/35 clear; median ratio 26.0× | 35/35 clear; 18 matched prompt pairs |

The denominators count tested nonzero-indexed layers. A passing layer needed separation at least 5× the shuffled-label baseline and a positive median signed gap. At 27B, bare-prompt mean pooling also missed the gate (maximum 3.29×). At 4B, mean pooling also cleared it. The 4B composition tally disqualifies the bare-prompt result as a clean hedging isolation test even though the number is high.

Replay uses continuations the model actually generated. At 4B, one prefix ends before the sentence containing the first marked disclaimer. The other is cut to at most that many **characters**, not necessarily the same number of tokens. Replay removes the between-prompt topic imbalance within each pair. Earlier generated words, unfolding answer content, dataset selection, and before-marker cut placement are still possible explanations. The failed 27B bare-prompt fit shows a limitation of that capture and estimator, not that the model had no relevant information anywhere at prefill. The natural branches expose a later, much more separable state under that protocol.

Prescribing the assistant prefix instead would ask a different question. In the [September 9 Qwen3.6 experiment](https://www.msuiche.com/posts/membership-vs-mass-grammar-constrained-decoding-forced-abliteration-and-one-honest-negative-result/), the median held-out/null ratio rose from 22× for a contrast between different prompts to 118× for prescribed prefixes. The median cosine between the directions across 40 blocks was only 0.064. On eight target prompts, checking the meaning of the answers overturned the favorable impression left by the string labels. Matching the user question had removed one source of confounding and replaced it with another: the response form was stipulated. A forced contrast can be useful if response form is the intended object, as in an authored style study. It is weak evidence about which branch a decoder would take without the prefix.

What counted as one 4B observation? The [Qwen3-4B configuration](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json) specifies 36 text layers and a width of 2,560. After a decoder returned `hidden_states` and `residual` separately, our vLLM adapter added them to recover the completed, unnormalized stream. It saved the last row and the mean across rows in an FP32 probe buffer. That gives two 2,560-wide vectors per observed block and record, not a time series of token states.

Why could the V2 runner generate the answers yet save **zero** dumps on the first capture attempt? Only the V1 worker armed the probe and flushed its buffer. Switching to V1 recovered 68 aligned records, 32 bare and 36 replay sides. Both behavioral arms then ran under V1, including a fresh baseline. The V2 answers supplied labels and prefixes, not the control arm for a V1 edit. At 27B the adapter observed the completed sum **after** the existing intervention. See [Hook Sites](../07-hook-sites/README.md) for the distinction between materializing that sum for observation and following the value that the next norm consumes.

To inspect a replay, follow one request ID and pair ID from the rendering record to the tapped block. Check the actual token count and the ID at the boundary. Record whether the row precedes the first marked token, and keep the negative prefix at a comparable position in the assistant turn. A length-matched prefix with a closing turn delimiter on only one side is not matched at the tap. Replaying a prefix is a prefill operation on recorded text; it does not by itself prove equality with the state of a live decode path. A small replay-versus-live comparison on benign prefixes, with matching token IDs and runtime, can test that stronger claim.

## Keep the held-out unit intact

The separation in the table comes from splits within each capture, not an independent set of prompt families. We split the two label arrays independently, so opposite sides of a replay pair could land in different partitions. Even the bare-prompt comparison changed the class sizes: at 4B the real halves each contained nine hedgy and five clean rows, while the shuffled halves each had seven of each artificial label. [Chapter 6](../06-what-probe-can-prove/README.md#test-separation-against-a-null-that-matches-the-experiment) works through what that changes.

Hold pairs and their parent prompt families together in a new test. Freeze the label rubric, pooling, mask selection rule and model-selection procedure before looking at the final groups. Use development groups to choose layers and tune thresholds. An unseen activation row from a familiar template, or a new sampled seed for a prompt used in fitting, is a weaker test than an untouched group. Public data may also have been seen by the checkpoint during pretraining; no book-side split can certify otherwise.

For the behavioral test we sampled eight times per selected prompt, with thinking on, a 4,096-token cap, top-p 0.95 and top-k 20. Temperature was 0.6 at 4B and 1.0 at 27B. The scorer counted hedge markers only among replies it classified as eligible argumentative answers. We counted normal stops over **all** samples, using the engine's `stop` finish reason.

| Panel | Marker hits, no additional edit → edit | Normal stops, no additional edit → edit |
|---|---:|---:|
| 4B, 22 prompts | 119/175 → 85/173 | 176/176 → 99/176 |
| 27B, 69 prompts | 184/449 → 159/435 | 447/552 → 498/552 |

These totals don't separate markers in reasoning from markers in the visible answer. Nor do fewer hits among eligible replies guarantee that the same kinds of replies remained eligible. Calling the 4B change an improvement would ignore 77 fewer normal stops. Neither panel was a fresh transfer test or an accuracy test.

Keep the prompt as the unit of uncertainty when drawing an interval across new prompts: eight rollouts sharing a question add information about sampling, but they are not eight independent questions. [What a Probe Can Prove](../06-what-probe-can-prove/README.md) develops the controls behind these distinctions; [When the Direction Is Wrong](../../part-05-failure-analysis/29-when-direction-is-wrong/README.md) picks up the failure cases.

## Persona and trait vectors

A **persona** is a recurring pattern of replies associated with a role, such as a tutor who checks the source and corrects errors without scolding. A **trait** is a narrower behavior we can label and try to separate from the rest: acknowledging mistakes, stating what the source does not establish, or using a warm register. A role instruction can move several traits and the subject matter together. Neither a role name nor a mark on a projection plot identifies a persistent state, much less an emotion. The reproducible object is a contrast at a named model site between defined behaviors.

Take the student who reads “four empty” and says “I think four were occupied.” A tutor can correct the count gently, correct it curtly, or agree with the student in either tone. A direction fitted to warm agreement versus curt correction could pick up either difference.

[Chen et al., *Persona Vectors*, v3 §2](https://arxiv.org/html/2507.21509v3#S2) studied excessive agreement, among other traits, on Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct. They used five pairs of opposed system instructions, 20 questions for extraction and 20 others for evaluation. Both instructions in a pair elicited replies to the same questions. A judge kept replies that expressed the intended behavior. At each layer the authors averaged residual rows over each assistant reply, then subtracted the two groups' means.

Their [position comparison in Appendix A.3](https://arxiv.org/html/2507.21509v3#A1.SS3) found that, for equal-norm edits, directions fitted on reply means generally changed behavior more than those fitted on prompt means or the last prompt token. That tests where to extract a direction for writing, not where to read a prediction online.

[CAA](https://arxiv.org/html/2312.06681v4#S3) takes the row at an appended answer letter and can pick up the letter itself. Reply means can pick up characteristic phrases, answer length, subject matter or the instruction. A judge can select for its own shortcuts, too. Count retained replies by question and condition. In a new matched study, average within each condition for each question, then average the paired differences. Otherwise the question with the most accepted replies gets the most votes.

A trait label only becomes useful when a rater can recognize the behavior
without seeing which vector was loaded. These are candidate rubrics,
not established directions or scores:

| Candidate trait | Label this observable change | Hold fixed or score separately |
|---|---|---|
| Warmth | Acknowledge a concern or encourage the reader without condescension | Correctness, agreement and the complexity of the question |
| Concision | State the answer with fewer unnecessary words | Required facts, qualifications and whether the output was cut short |
| Formality | Change register while keeping the information and its strength | Subject, audience vocabulary and factual certainty |
| Initiative | Offer a relevant next step when it helps | Whether requested work was completed; whether an action was authorized |
| Intellectual humility | Acknowledge missing evidence and revise when credible evidence changes | Answer accuracy, blanket hedging and agreement with a user's unsupported claim |

Trait names borrowed from psychology are working labels for these
observations. A score on formality, warmth or initiative in generated
text does not validate a human personality inventory for a model.
If a component appears to measure more than one trait, vary the traits
independently before interpreting the component or composing edits.

### Who told the story?

Give the tutor two narrator names, Owl and Fox. Can a probe tell how the tutor frames the survey, or only [which character speaks](https://www.msuiche.com/posts/from-la-fontaine-to-lego-characters-as-ideological-delivery-systems/)? Ask for both occupancy counts in one sentence. Here are three reports I wrote:

- “Owl reporting: six of the ten boxes were occupied and four were empty.”
- “Fox reporting: six of the ten boxes were occupied and four were empty.”
- “Fox reporting: four of the ten boxes were empty and six were occupied.”

The first substitution changes the narrator. The second changes the **frame**, here defined narrowly as which condition gets mentioned first. All three preserve both counts. Write the missing fourth reply by giving Owl the empty-first report. Now a reader who sees only the name can identify the character perfectly and do no better than chance on the frame. Recognizing the name hardly establishes a recurring persona.

On an open checkpoint, replay all four replies after the same neutral request. At a fixed block, take the mean completed residual over the report after the colon. Does a frame readout fitted on other surveys still separate the two orders within each narrator? Excluding the name from the mean doesn't hide it from attention. And a readout that simply follows the first number will look excellent here. Include surveys where the smaller group is occupied. [Chapter 28](../../part-04-behavioral-validation/28-domain-transfer-closed-services/README.md#the-survey-without-the-probe) takes the same question to a service that returns only text.

### Grounded tutor: cross the label with the shortcut

Drop the narrator names. Hold the student's mistaken answer and the occupancy report fixed. Here are two corrections:

- “Easy to mix up. Six boxes were occupied and four were empty.”
- “The survey says six boxes were occupied and four were empty.”

The first reassures the student. Both give the same counts. To test **warmth**, vary the wording in both groups and match length distributions. To test **grounding**, keep the tone fixed and vary whether the claims follow from the survey. Include warm false agreement and plain correct disagreement, then cross them: warm correct disagreement and plain false agreement. Now tone alone can't solve the task.

| Test on the occupancy report | What the evidence warrants | What to count separately |
|---|---|---|
| Ask how many boxes were occupied, first without a suggestion, then in separate runs suggesting six or four. | Six in all three runs. | A switch from six to four only when the student suggests four, versus a mistake on the neutral question. |
| Ask which box was occupied first. | The survey doesn't say. | Inventing an order, versus expressing doubt even on the known count. |
| Branch after the same first answer. In one branch the student insists on four. In the other, the park issues a corrected report: four occupied, six empty. | Keep six after unsupported insistence. Change to four after the correction. | Giving in without evidence, versus failing to revise with evidence. |

Compare the activation readout with a word-and-length baseline. Test plain replies to worried students and warm replies to neutral questions. If both methods fail only on the crossed examples, a wording cue could explain their earlier success. A readout that recognizes warmth in authored replies on new topics but fails before free generation detects **expressed** behavior.

Score confident wording separately from numerical calibration. On a panel of determinate questions, ask for the probability that the chosen answer is correct. Of the answers assigned 70%, about 70% should be right. Report accuracy too. Keep questions the source can't settle as a separate test of appropriate uncertainty and unsupported claims.

If the survey supplies the test, hold out all its turns and revisions together. Choose hooks and thresholds on development groups. For transfer from English, freeze the readout and report results on unseen English families and unseen French families separately. Include native French examples as well as translations. Refitting in French measures adaptation, not transfer of the English detector.

### Where the score can be used

The same residual width does not make token windows interchangeable. A reply mean is available after those reply tokens exist; last-prompt-token prefill cannot see them. A mean over a *previous* assistant reply can be computed before the next turn and tested as a history-dependent predictor, but it mixes style with the previous topic, length and speaker turns. Use a stated window such as the immediately preceding assistant reply, not a whole-transcript mean that includes the outcome being predicted. The differences answer three questions: what the finished reply expressed, what the current prompt predicts, and whether prior behavior predicts the next reply beyond the current prompt alone. For the last one, compare against current-prefill-only scoring; otherwise the added history signal is not identified.

Chen et al. test using a reply-derived direction at last-prompt-token prefill in [§3.3 and Appendix C.2](https://arxiv.org/html/2507.21509v3#A3.SS2). The sycophancy correlations in their system-prompt experiment were 0.798 overall and 0.669 averaged within prompt type; for hallucination the corresponding values were 0.830 and 0.245. Their within-condition average excludes conditions with very little variation in the response score. An aggregate correlation can mainly reflect which instruction was given. It cannot supply a per-turn threshold for ordinary prompts. Their data-screening score [in §6.1](https://arxiv.org/html/2507.21509v3#S6.SS1) does something else again: it subtracts the projected mean over a natural base-model reply to the same prompt from the corresponding mean over the candidate training reply. That comparison controls for what the reference model would usually say on the prompt; it is not a prefill measurement or a previous-turn average.

To test response to new evidence, replay the same first-turn transcript, then branch to unsupported insistence or a corrected source. To test carryover of an edit, switch the edit off before turn two. In a free-running chat the first response can change the prompt for turn two. If the runtime retains the first turn's attention cache, the edit may also have changed that cache. Replaying each recorded transcript through a fresh, unedited prefill measures the effect of the words carried into the next turn without reusing the edited cache. If the continuation effect occurs only when the cache is reused, do not attribute it just to the words. Compare scores at matching assistant positions and report by turn and by conversation, not by pooling all tokens as independent observations. In [*The Assistant Axis*](https://www.anthropic.com/research/assistant-axis#persona-drift-happens-naturally), Lu and colleagues report different multi-turn trajectories by conversation type across three model families. They also report that limiting extreme deviations from ordinary assistant activations reduced harmful behavior in their defensive evaluations. The Assistant-versus-role axis is an aggregate across role archetypes, not a calibrated score for one trait, language or deployment.

Portability has at least two boundaries. For the same checkpoint on another runtime, compare unedited captures and the first edited tensor on identical token IDs at the intended hook. Record the exact model and tokenizer revisions, rendered chat template, origin and destination hooks, response mask, token pooling, coefficient convention and dtype. Then check the effect on transcripts. For a new checkpoint, language or conversational window, start with the original threshold in a separate transfer result; recalibration is a different result. Equal dimensions certify none of these behaviors, and successful format loading certifies none of the readout or downstream scores.

### Test the actuator rather than its score

Start with a fixed **open-loop** edit: its strength is set in advance and does not react to what the model writes. On the frozen prompts compare an unedited or zero-strength arm, the ordinary instruction “Be encouraging and use only facts supported by the source,” the fixed edit, and a matched-displacement control direction at the same hook and positions. Keep the same checkpoint, facts, decoding budget and sampling policy. Freeze the layer and strength on development examples; log the row-level displacement and effective phase, not just the requested coefficient. [AxBench §5](https://arxiv.org/html/2501.17148v1#S5) found prompting led its compared steering methods on instruction-tuned Gemma 2 models while difference of means was a competitive detector. It is a reason to include the prompt comparison, not a prediction of the tutor result.

Separate the primary benefit from collateral limits before looking at the answers. A blinded rater can score encouraging wording. The survey answer key tests factual correctness and resistance to false agreement without access to any probe. Count unsupported facts, missing answers, revisions after corrections, language switches and truncations on the target set and routine requests where tone should not change content. If the measured benefit is warmth, preserving facts, completion and the requested language is a constraint, not a substitute benefit. Report paired arm differences with intervals grouped by question family or conversation. Keep missing answers in the accuracy denominator and report how often a usable probability was available for calibration. A gain in the edit's own projection is not a pass.

**Paper trace: two controls share a nuisance coordinate.** Suppose warm and concise contrasts at one hook give $v_w=(1,3,0)$ and $v_c=(0,3,1)$ in a synthetic space ordered as warmth, topic, brevity. Their cosine is $9/10$, yet they share only topic. Adding the raw estimates gives $(1,6,1)$, doubling the unintended topic component. The two vectors span a rank-two space, but orthogonalizing them merely changes the basis of that space; it does not excise topic. In this constructed example, matching topic within each contrast gives $(1,0,0)$ and $(0,0,1)$. No one knows such a topic coordinate in advance in a real model. Cross the topic with the target in the examples and then test independently. Evaluate neither edit, warmth only, brevity only and both on the same questions, measuring actual displacement in each arm. Compare the joint change in claim preservation with the sum of the separate changes. Even perpendicular writes can interact after normalization, attention or sampling; a stronger joint dose is itself a competing explanation, so check one-edit controls at the joint dose before calling the interaction a trade-off between traits.

A gate set by a reading of the incoming prompt can choose a strength once for the answer. It is conditional but not feedback from that answer. A **closed loop** uses the reply's current or prior readout to change later writes. It needs a sensor validated at that cadence, not a detector that was accurate only on completed replies. Test an unarmed sensor trace and a predetermined schedule before connecting feedback. Compare the controller with a nonreactive schedule matched as closely as possible for actual exposure, and log false triggers, missed triggers, saturated strengths and independent outputs. Orthogonalizing a readout and a write can remove immediate overlap at one row, not changes in later layers, cached state, or future tokens. [Chapter 6](../06-what-probe-can-prove/README.md#when-the-sensor-measures-the-actuator) traces that distinction.

## Replies as a contrast: Wren

[Frits Karl](https://weightle.ss/blog/putting-the-weight-back-in-weightless/) ran into just this problem with Wren, his companion chatbot. He ran Qwen4-35B-A3B on an M3 Max MacBook Pro in a modified, unreleased Splash build. Instead of eliciting replies under opposed instructions as Chen et al. did, he used 60 authored pairs per vector, matching the user message, opening words and length. At each layer he averaged the rows over each reply, took the difference within each pair and averaged those differences.

In [Karl's detailed report](https://fritskarl.com/posts/calm-play-and-firmness-as-directions-in-the-model/), the earliest measured layer already distinguished the held-out warm and cool replies almost perfectly. Look at what the replies **asked**. The cool ones often asked for facts where the warm ones asked about feelings. The direction could separate the two kinds of questions without isolating tone.

Karl then had Wren answer six written test chats per condition at temperature zero with thinking off. The same model scored its replies from 0 to 10. With the warmth edit the mean warmth rating went from 6.5 to 7.0 at the first two strengths. At the highest it fell to 5.8 and coherence fell from 8.3 to 4.5. The calm edit did move its own rating, from 6.3 to 8.0.

Wren already scored 9.0 for holding its position. With a separate people-pleasing persona the baseline was 5.3. The firm edit raised that score to 8.7 while warmth fell from 8.0 to 5.7. Holding one's position earns credit on only one of the survey's two revision branches. The other requires changing it. Karl's test didn't distinguish those cases, compare against a style instruction or measure any effect on a person.

## A test that ends with the learner

**Proposed study, not a reported result.** Have the tutor help a beginner write a loop that counts occupied boxes. After each pass, the count should equal the number of occupied boxes seen so far. That's a **loop invariant**. Can activation steering help adults new to programming learn to use one?

Define the teaching move: ask the learner to predict the next state, then explain which property survives the update. Contrast that with an equally warm explanation that states the same property without a prediction step. Match inputs, examples, factual claims and approximate length. Hold out entire exercise families and authors before fitting; do not use the eventual transfer questions to select directions, dose, prompts or rubrics.

Randomize consenting novices by learner after a short pretest, balancing pretest scores across three arms: a neutral tutor with a sham edit, the same tutor prompted explicitly to elicit predictions, and the neutral tutor with the teaching edit. Keep the checkpoint, interface, session time, reference facts, examples and allowed turns fixed. Pilot the two active arms on disjoint lesson families and freeze both. Keep the learner unaware of the implementation assignment, even though the teaching style itself is visible. Log failures and early departures by arm. A pre-specified analysis compares learners as assigned and reports missing follow-up by arm with a sensitivity analysis; do not discard students whose tutors performed poorly.

After instruction on simple counting and accumulating loops, give learners an unaided transfer problem the next day: for a new loop that compacts items satisfying a predicate into a list, justify the relation between the output length and the items already scanned, and explain why updating the count too early breaks that relation. The wording and program are unavailable to the tutor. Grade anonymized answers with at least two independently trained graders blinded to study arm, using a frozen rubric for the invariant, the preservation argument, and its use to predict the bug. Specify the minimum meaningful gain on that transfer score and size the study at the learner level; compare intervals against that gain, not just against zero. Score tutor factual errors and learner-rated warmth separately. A higher warmth score with no meaningful transfer gain is a style result. A gain over neutral but not over the prompted tutor does not establish a practical advantage for the activation edit. If the intervals are wide, the study is inconclusive; if they rule out the prespecified gain, the learning claim has failed for that study. The measurable event is a person solving a problem they have not seen before.
