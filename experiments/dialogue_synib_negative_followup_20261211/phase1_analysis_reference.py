"""Operational input-removal categories, not information-theoretic synergy."""
from collections import Counter,defaultdict
COMBINATIONS=('TAV','TA','TV','AV','T','A','V')
SINGLES=('T','A','V');PAIRS=('TA','TV','AV');SUBSETS=PAIRS+SINGLES
CATEGORIES=('text_sufficient','av_single_sufficient','bimodal_candidate','strict_trimodal_candidate','negative_transfer','unresolved')
LABELS=dict(text_sufficient='文本充分且完整输入判对',av_single_sufficient='A/V单模态已充分（补充项）',bimodal_candidate='双模态协同候选',strict_trimodal_candidate='严格三模态协同候选',negative_transfer='广义负迁移',unresolved='七种输入均未解决')

def categorize(predictions,label,eligible):
    raw={k:int(predictions[k])==int(label) for k in COMBINATIONS}
    correct={k:raw[k] and bool(eligible[k]) for k in COMBINATIONS}
    if correct['TAV']:
        if correct['T']:category='text_sufficient'
        elif correct['A'] or correct['V']:category='av_single_sufficient'
        elif any(correct[k] for k in PAIRS):category='bimodal_candidate'
        else:category='strict_trimodal_candidate'
    else:
        category='negative_transfer' if any(correct[k] for k in SUBSETS) else 'unresolved'
    return dict(category=category,raw_correct=raw,correct=correct,
                text_negative=correct['T'] and not correct['TAV'])

def aggregate(rows):
    counts={k:0 for k in CATEGORIES}
    for r in rows:counts[r['category']]+=1
    full=sum(r['correct']['TAV'] for r in rows);text=sum(r['correct']['T'] for r in rows)
    harmed=sum(r['text_negative'] for r in rows);rescued=sum(r['correct']['TAV'] and not r['correct']['T'] for r in rows)
    assert rescued-harmed==full-text
    return dict(n=len(rows),categories=counts,tav_correct=full,text_correct=text,
                tav_raw_correct=sum(r['raw_correct']['TAV'] for r in rows),
                text_negative=harmed,text_rescued=rescued,
                joint_candidates=counts['bimodal_candidate']+counts['strict_trimodal_candidate'],
                subset_oracle_correct=sum(any(r['correct'][k] for k in SUBSETS) for r in rows),
                seven_input_oracle_correct=len(rows)-counts['unresolved'])

def summarize_samples(samples,classes):
    result=aggregate(samples);physical=defaultdict(list);dialogs=defaultdict(list);labels=defaultdict(list)
    for row in samples:
        physical[''.join(k for k in SINGLES if row['physical'][k]) or 'none'].append(row)
        dialogs[row['dialogue_id']].append(row);labels[int(row['label'])].append(row)
    result.update(dialogues=len(dialogs),by_label={name:aggregate(labels[i]) for i,name in enumerate(classes)},
                  by_physical={k:aggregate(v) for k,v in physical.items()},
                  by_dialogue={k:aggregate(v) for k,v in dialogs.items()})
    return result
