import json
from app.answer_core import date_scope,candidates,select,accepted_yes

def test_date_scope_never_grants_permission():
    records={'a':{'publication_date':'2017-07-06'},'b':{'publication_date':'2024-04-15'},'c':{'publication_date':'2017-07-06'}}
    assert date_scope('Under July 6, 2017 circular',records,{'a','b'})=={'a'}
    assert date_scope('Under April 2024 circular',records,{'a','b'})=={'b'}

def test_extract_exact_passage():
    text='A complete application is required. Activation takes three working days.'
    sources={'S1':{'text':text,'title':'Test'}}
    start=text.index('three');end=start+len('three working days')
    found=candidates('How long?',sources,lambda q,t:{'start':start,'end':end,'margin':8})
    out=json.loads(select('How long?',found,lambda q,x:True))
    c=out['claims'][0]; assert c['claim']==c['quote'] and c['quote'] in text and c['source_id']=='S1'

def test_low_margin_abstains():
    found=candidates('unknown',{'S1':{'text':'Example text.'}},lambda q,t:{'start':0,'end':7,'margin':1})
    assert json.loads(select('unknown',found,lambda q,x:True))['status']=='insufficient_evidence'

def test_judge_rejects():
    found=[dict(sid='S1',quote='irrelevant')]
    assert json.loads(select('unknown',found,lambda q,x:False))['status']=='insufficient_evidence'
    assert accepted_yes('YES.') and not accepted_yes('YES because...')


def test_unknown_edition_and_current_rules():
    rows = {'a': {'title':'Key Facts Statement (KFS)', 'publication_date':'2024-04-15',
                  'document_status':'historical_status_not_verified','withdrawal_marker_seen':True}}
    assert not date_scope('What do the latest KFS rules require?', rows, {'a'})
    assert not date_scope('Under the April 16, 2024 KFS circular?', rows, {'a'})
    assert date_scope('According to the KFS circular?', rows, {'a'}) == {'a'}
    assert date_scope('What interest rate applies?', rows, {'a'}) == {'a'}
    assert not date_scope('What do the RBI rules require right now?', rows, {'a'})

def test_distinct_passages_get_a_judgement():
    found = [dict(sid='S1',quote='unhelpful ' + str(i)) for i in range(10)]
    found.append(dict(sid='S2',quote='The supported fact.'))
    result = json.loads(select('question',found,lambda q,item:item['sid']=='S2',max_checks=2))
    assert result['claims'][0]['source_id'] == 'S2'


def test_independent_span_agreement_requires_the_same_fact():
    from app.answer_core import agreed_span
    assert agreed_span('"One working day."', 'one working day')
    assert not agreed_span('seven working days', 'one working day')
    assert not agreed_span('one day', 'one working day')
    assert not agreed_span('UNSUPPORTED', 'one working day')


def test_plain_questions_retain_topic_and_historical_scope():
    from app.answer_core import needs_query_rewrite, semantic_question
    plain = 'Does a savings account stop earning interest when it becomes inoperative?'
    dated = 'Under the January 1, 2024 RBI circular, ' + plain.lower()
    assert needs_query_rewrite(plain)
    assert needs_query_rewrite(dated)
    assert semantic_question(dated) == plain.lower()
    assert not needs_query_rewrite('Under the July 6, 2017 circular, who bears the burden of proof?')


def test_polar_evidence_must_address_the_requested_fact():
    from app.answer_core import normalize_question, polar_rank

    question = normalize_question('will i still get intrest if my savings acc is inoperative?')
    assert question == 'will i still get interest if my savings account is inoperative?'
    wrong = {'quote': 'After one year, savings customers must contact the bank.'}
    right = {'quote': 'Interest on savings accounts is credited on a regular basis.'}
    assert polar_rank(question, question, [wrong, right], [9.0, 0.0]) == [right]
    card_question = 'Can I obtain a debit card after I reactivate my savings account?'
    debit_txn = {'quote': 'Debit or credit transactions reactivate an inoperative savings account.'}
    assert not polar_rank(card_question, card_question, [debit_txn], [9.0])
