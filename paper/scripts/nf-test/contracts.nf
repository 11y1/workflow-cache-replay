def contract_results(String python, String checker, String manifest) {
    def command = [python, checker, manifest].execute()
    def output = new StringBuffer()
    def errors = new StringBuffer()
    command.consumeProcessOutput(output, errors)
    command.waitFor()
    if (command.exitValue() != 0) {
        throw new RuntimeException(errors.toString())
    }
    return new groovy.json.JsonSlurper().parseText(output.toString())
}

def fixture_cases(String manifest) {
    return new groovy.json.JsonSlurper().parse(new File(manifest)).cases
}
