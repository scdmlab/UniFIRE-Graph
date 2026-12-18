"""Event-macro validation target, shared by training and independent collection."""
def tasks(record):
    x = record["iou"]
    values = []
    for d in range(2,7):
        a = [row[d] for row in record["event_counts"].values() if row[d][0]+row[d][2] > 0]
        assert a
        values.append(sum(tp/(tp+fp+fn) for tp,fp,fn in a)/len(a))
    return x[0], x[1], sum(x[2:])/5, sum(values)/5, record["score"]


def quality(record):
    af, _, front, nonempty, _ = tasks(record)
    return .5*af + .25*front + .25*nonempty


def metric(records):
    assert len(records)==6
    return .75*sum(quality(x) for x in records)/6 + .25*quality(records[0])

