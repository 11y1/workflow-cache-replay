nextflow.enable.dsl=2

params.variant = 'valid'
params.mode = 'native'
params.keys = ''
params.input_dir = ''
params.worker = ''
params.python = ''

process PRODUCE {
    tag "$id"
    cache 'deep'
    maxForks 1
    input:
    tuple val(id), path(src)
    output:
    tuple val(id), path(src), path('candidate.tar')
    script:
    """'$params.python' -B '$params.worker' produce '$src' '$params.variant' candidate.tar"""
}

process CONSUME {
    tag "$id"
    cache false
    maxForks 1
    input:
    tuple val(id), path(src), path(bundle)
    output:
    path('receipt.json')
    script:
    """'$params.python' -B '$params.worker' consume '$src' '${bundle ?: 'unused'}' '$params.mode' receipt.json"""
}

workflow {
    inputs = channel.fromList(params.keys.tokenize(',')).map { id ->
        tuple(id, file(params.input_dir + '/' + id + '.tar'))
    }
    if (params.mode == 'native') {
        CONSUME(inputs.map { id, src -> tuple(id, src, []) })
    } else {
        CONSUME(PRODUCE(inputs))
    }
}
