Fastest bigram packages

Problem:
* Gensim is too heavy for just getting bigrams
* Scikit-Learn CounterVect N-gram is mindless

Ideas:

prototype I
```python

from collections import Counter
from more_itertools import windowed, replace, value_chain

sentences = ["this is new york baby again!".split(), 
             "new york and baby again!".split()]

print(sentences)

threshold = 2
window_size = 2

count = Counter('_'.join(t) for t in windowed(value_chain(*sentences), window_size))
bigrams = (t for t, c in count.most_common() if c >= threshold)
bigrams_mapper = {tuple(t.split("_")):t for t in bigrams}

# our predict function
def replacer(sentence):
    # smart replacer
    # place for improvement
    
    for key, value in bigrams_mapper.items():
        pred = lambda *args: args == key  
        substitutes = [value]
        
        sentence = [t for t in replace(sentence, pred, substitutes, window_size=window_size)]
    return sentence

print([s for s in map(replacer, sentences)])
```

prototype II

```python
from cytoolz import (
    compose,
    frequencies,
    itemfilter,
    partial,
    sliding_window,
    map,
    concatv,
)
from more_itertools import replace

...
def ngram(sentences, window_size=2):
    return sliding_window(window_size, concatv(*sentences))

def clip(item, threshold=2):
    _, v = item
    return v >= threshold

def ngrams(sentences, threshold=5, window_size=2):

    wordcount = compose(frequencies, partial(ngram, window_size=window_size))
    dictionary = itemfilter(partial(clip, threshold=threshold), wordcount(sentences))

    return dictionary

...

bigrams_mapper = {t: "_".join(t) for t in ngrams(sentences, threshold=2, window_size=2)}
replacer = partial(replacer, bigrams_mapper=bigrams_mapper)
new_sentences = map(replacer, sentences)
print([s for s in new_sentences])
```
        
